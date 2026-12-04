"""Cases for `mkr-rig`'s `anim` module (the property store): a scene of keyed and driven properties, dumped as a scene
file, with the values Blender's evaluation gives them on a dozen frames (fractional ones too).

    bl -b --factory-startup --python mkr/mkr-rig/tests/blender/anim_cases.py -- mkr/mkr-rig/tests/data/anim

Writes OUTDIR/props/ (the scene file), OUTDIR/props_expect.json (per property: its owner, path, index, its RNA type
and hard range, its value on each frame) and OUTDIR/cycle/ (two drivers reading each other).

The scene: objects keyed on every channel with constant, linear and Bezier keys (long free handles, vector handles)
and both extrapolations; integer, boolean and float custom properties keyed by `keyframe_insert` and by
`keyframe_points.insert` with fractional values; `hide_render`, `hide_viewport` and an enum keyed; a muted curve, a
curve without keys, two curves on one property, a curve and a driver on one property, an action at an influence of
0.5 blending by addition without NLA; a curve on a bone that does not exist; bone channels and constraint influences
keyed past 1 and below 0; a shape key keyed past its slider range; a chain of drivers three deep (made in reverse
order); every driver type; expressions with every function the parser takes and `frame`; drivers whose curves have
keys or a Generator (additive, second order); a driver reading a transform (with its target's matrices recorded);
a camera's lens keyed below its range; a curve point and its bevel keyed; a node socket driven past its range.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py anim` after it.
"""

import importlib.util
import json
import math
import os
import random
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "scene_dump", os.path.join(HERE, "..", "..", "..", "..", "mkmmd", "blender", "scene_dump.py")
)
scene_dump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene_dump)

out = sys.argv[sys.argv.index("--") + 1]
random.seed(13)

FRAMES = [-5.0, 1.0, 2.5, 4.75, 7.0, 10.0, 12.3, 15.5, 19.999, 20.0, 24.25, 30.0, 37.6, 45.0]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end, sc.render.fps = 1, 48, 30


def link(ob):
    sc.collection.objects.link(ob)
    return ob


def empty(name, loc=(0.0, 0.0, 0.0)):
    ob = link(bpy.data.objects.new(name, None))
    ob.location = loc
    return ob


def action_of(idb):
    ad = idb.animation_data or idb.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(idb.name + "Action")
    return ad.action


def raw_curve(idb, path, index, keys, interp="LINEAR", extrapolation="CONSTANT"):
    """A curve made by `fcurves.new` and `keyframe_points.insert` (no flags from the property)."""
    fc = action_of(idb).fcurves.new(path, index=index)
    for f, v in keys:
        k = fc.keyframe_points.insert(f, v)
        k.interpolation = interp
    fc.extrapolation = extrapolation
    return fc


def keyed(idb, path, index, keys, interps=None, extrapolation="CONSTANT"):
    """Keys by `keyframe_insert` (the property's own flags), values set through the path."""
    for i, (f, v) in enumerate(keys):
        holder, prop = split(idb, path)
        if prop.startswith("["):
            holder[prop[2:-2]] = v
        elif index >= 0 and hasattr(getattr(holder, prop), "__len__") and not isinstance(getattr(holder, prop), str):
            arr = getattr(holder, prop)
            arr[index] = v
        else:
            setattr(holder, prop, v)
        idb.keyframe_insert(path, index=index, frame=f)
    fc = idb.animation_data.action.fcurves.find(path, index=max(index, 0))
    if interps:
        for k, it in zip(fc.keyframe_points, interps):
            k.interpolation = it
    fc.extrapolation = extrapolation
    return fc


def split(idb, path):
    """The struct holding the path's last property, and that property's name (`["x"]` for an ID property)."""
    if path.endswith('"]') and path.rfind('["') >= 0 and (path.rfind('["') == 0 or path[path.rfind('["') - 1] != "s"):
        cut = path.rfind('["')
        head = path[:cut]
        return (idb.path_resolve(head) if head else idb), path[cut:]
    cut = path.rfind(".")
    if cut < 0:
        return idb, path
    return idb.path_resolve(path[:cut]), path[cut + 1 :]


def add_driver(idb, path, index, kind, expression, variables, keep_generator=True):
    """`variables`: (name, id, path) single properties, or ("name", "TRANSFORMS", id, transform_type, space)."""
    fc = idb.driver_add(path, index) if index >= 0 else idb.driver_add(path)
    d = fc.driver
    d.type = kind
    if kind == "SCRIPTED":
        d.expression = expression
    for var in variables:
        v = d.variables.new()
        v.name = var[0]
        if var[1] == "TRANSFORMS":
            v.type = "TRANSFORMS"
            v.targets[0].id = var[2]
            v.targets[0].transform_type = var[3]
            v.targets[0].transform_space = var[4]
        else:
            v.type = "SINGLE_PROP"
            t = v.targets[0]
            t.id_type = var[1].id_type if hasattr(var[1], "id_type") else "OBJECT"
            t.id = var[1]
            t.data_path = var[2]
    if not keep_generator:
        for m in list(fc.modifiers):
            fc.modifiers.remove(m)
    return fc


# --- Objects keyed on their channels ---------------------------------------------------------------------------

mover = empty("Mover")
mover.rotation_mode = "XYZ"
fx = keyed(mover, "location", 0, [(1, 0.0), (10, 2.0), (20, -1.0), (30, 3.0)], ["CONSTANT", "LINEAR", "BEZIER", "BEZIER"])
fy = keyed(mover, "location", 1, [(5, 1.0), (15, -2.0), (25, 0.5)], ["LINEAR"] * 3, "LINEAR")
fz = keyed(mover, "location", 2, [(5, 0.0), (18, 4.0), (28, 1.0)], ["BEZIER"] * 3, "LINEAR")
# Long free handles on z's middle key (longer than the segments: shortened), a vector handle on its last.
k = fz.keyframe_points[1]
k.handle_left_type, k.handle_right_type = "FREE", "FREE"
k.handle_left = (2.0, 6.5)
k.handle_right = (40.0, 1.0)
fz.keyframe_points[2].handle_left_type = "VECTOR"
fz.keyframe_points[0].handle_right_type = "FREE"
fz.keyframe_points[0].handle_right = (9.0, -3.0)
fz.update()
keyed(mover, "rotation_euler", 0, [(1, 0.0), (12, 2.5), (30, -1.0)])
keyed(mover, "rotation_euler", 2, [(3, 1.0), (22, -3.5)], ["LINEAR", "LINEAR"], "LINEAR")
keyed(mover, "scale", 1, [(1, 1.0), (15, -0.5), (35, 2.0)], ["LINEAR", "BEZIER", "BEZIER"], "LINEAR")
keyed(mover, "delta_location", 0, [(1, 0.0), (20, 1.5)])
mover["f"] = 0.0
mover.id_properties_ui("f").update(min=-100.0, max=100.0)
keyed(mover, '["f"]', -1, [(1, 0.2), (9, 0.9), (21, -0.4), (33, 0.6)])
mover["i"] = 0
keyed(mover, '["i"]', -1, [(1, 0), (8, 3), (16, -2), (30, 7)], ["LINEAR"] * 4)
mover["b"] = False
keyed(mover, '["b"]', -1, [(1, False), (9, True), (21, False)], ["LINEAR"] * 3)
mover["fr"] = 0.5
mover.id_properties_ui("fr").update(min=0.0, max=2.0)
keyed(mover, '["fr"]', -1, [(1, -1.0), (30, 3.0)], ["LINEAR", "LINEAR"])

spinner = empty("Spinner", (1.0, 2.0, 0.0))
spinner.rotation_mode = "QUATERNION"
for c, keys in enumerate(
    [[(1, 1.0), (20, 0.2), (40, 0.6)], [(1, 0.0), (20, 0.7)], [(1, 0.0), (20, -0.5), (40, 0.3)], [(10, 0.1), (30, 0.9)]]
):
    keyed(spinner, "rotation_quaternion", c, keys)

# Flags keyed by keyframe_insert: hide_render, hide_viewport, an enum, a float with a hard range keyed past it.
flags = empty("Flags")
keyed(flags, "hide_render", -1, [(1, False), (10, True), (20, False)], ["LINEAR"] * 3)
keyed(flags, "hide_viewport", -1, [(1, True), (15, False)], ["LINEAR"] * 2)
keyed(flags, "empty_display_type", -1, [(1, "ARROWS"), (12, "CUBE"), (24, "PLAIN_AXES")], ["LINEAR"] * 3)
keyed(flags, "empty_display_size", -1, [(1, 1.0), (20, -2.0)], ["LINEAR"] * 2)
turn = flags.constraints.new("COPY_ROTATION")
turn.name = "Turn"
turn.target = spinner
keyed(flags, 'constraints["Turn"].influence', -1, [(1, 0.2), (10, 1.3), (30, -0.4)], ["LINEAR"] * 3)

# Curves made raw: fractional values on integer, boolean and enum properties.
raw = empty("Raw")
raw["i"] = 0
raw["b"] = False
raw_curve(raw, '["i"]', 0, [(1, 0.3), (10, 2.6), (20, -1.5), (30, -2.5)])
raw_curve(raw, '["b"]', 0, [(1, 0.0), (10, 1.0), (20, 0.3), (30, -0.6)])
raw_curve(raw, "hide_render", 0, [(1, 0.0), (10, 1.0), (20, 0.4)])
raw_curve(raw, "empty_display_type", 0, [(1, 1.0), (10, 6.0), (20, 2.4)])
raw.location = (0.25, 0.0, 1.5)
muted = raw_curve(raw, "location", 0, [(1, 3.0), (10, 9.0)])
muted.mute = True
raw_curve(raw, "location", 1, [(1, 1.0), (10, 1.0)])
dup = raw_curve(raw, "delta_location", 1, [(1, 5.0), (10, 7.0)])
dup.data_path = "location"
action_of(raw).fcurves.new("location", index=2)  # no keys
raw_curve(raw, "scale", 2, [(1, 1.0), (10, 2.0)])
raw_curve(raw, "rotation_euler", 1, [(1, 0.0), (10, 1.0)], "BEZIER", "LINEAR")
sampled = raw_curve(raw, "delta_scale", 0, [(1, 1.0), (10, 3.0), (14, 2.0)], "BEZIER", "LINEAR")
sampled.convert_to_samples(1, 14)
raw.animation_data.action_influence = 0.5
raw.animation_data.action_blend_type = "ADD"

# --- An armature: bone channels, a constraint influence past 1, a curve on a bone that does not exist ----------

arm = bpy.data.armatures.new("RigData")
rig = link(bpy.data.objects.new("Rig", arm))
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, head, tail, parent in [("alpha", (0, 0, 0), (0, 0, 1), None), ("beta", (0, 0, 1), (0, 0.3, 2), "alpha")]:
    b = arm.edit_bones.new(name)
    b.head, b.tail = head, tail
    if parent:
        b.parent = arm.edit_bones[parent]
bpy.ops.object.mode_set(mode="OBJECT")
alpha, beta = rig.pose.bones["alpha"], rig.pose.bones["beta"]
beta.rotation_mode = "XYZ"
keyed(rig, 'pose.bones["alpha"].location', 1, [(1, 0.0), (15, 0.8), (30, -0.3)])
for c, keys in enumerate([[(1, 1.0), (25, 0.5)], [(1, 0.0), (25, 0.5)], [(5, 0.0), (25, -0.4)], [(1, 0.0), (25, 0.3)]]):
    keyed(rig, 'pose.bones["alpha"].rotation_quaternion', c, keys)
keyed(rig, 'pose.bones["alpha"].scale', 2, [(1, 1.0), (20, 1.6)], ["LINEAR", "LINEAR"], "LINEAR")
keyed(rig, 'pose.bones["beta"].rotation_euler', 0, [(1, 0.0), (18, 1.2), (36, -0.6)], ["CONSTANT", "BEZIER", "BEZIER"])
follow = beta.constraints.new("COPY_LOCATION")
follow.name = "Follow"
follow.target = mover
keyed(rig, 'pose.bones["beta"].constraints["Follow"].influence', -1, [(1, 0.0), (10, 1.5), (20, -0.5)], ["LINEAR"] * 3)
raw_curve(rig, 'pose.bones["ghost"].location', 0, [(1, 0.0), (10, 5.0)])
raw_curve(rig, 'pose.bones["alpha"].constraints["missing"].influence', 0, [(1, 0.0), (10, 1.0)])

# --- Shape keys: one keyed past its slider range, a chain of drivers three deep made in reverse order ----------

me = bpy.data.meshes.new("FaceMesh")
me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
face = link(bpy.data.objects.new("Face", me))
face.shape_key_add(name="Basis")
for n in ("k1", "k2", "k3", "k4", "k5"):
    face.shape_key_add(name=n, from_mix=False)
key = me.shape_keys
key.name = "FaceKeys"
kb = key.key_blocks
kb["k1"].slider_min, kb["k1"].slider_max = -0.5, 1.0
kb["k4"].slider_max = 1.0
kb["k5"].slider_max = 2.0
keyed(key, 'key_blocks["k1"].value', -1, [(1, 0.0), (10, 1.5), (20, -1.0), (34, 0.4)])
# The chain's head reads another mesh's shape key through its object (`data.shape_keys...`, as a rig's drivers do;
# through this mesh's own object it would be a dependency cycle).
src_me = bpy.data.meshes.new("SrcMesh")
src_me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
src = link(bpy.data.objects.new("Src", src_me))
src.shape_key_add(name="Basis")
src.shape_key_add(name="s1", from_mix=False)
src_me.shape_keys.name = "SrcKeys"
keyed(src_me.shape_keys, 'key_blocks["s1"].value', -1, [(1, 0.0), (12, 0.9), (26, 0.1)])
add_driver(key, 'key_blocks["k4"].value', -1, "SCRIPTED", "v * 3", [("v", key, 'key_blocks["k3"].value')])
add_driver(key, 'key_blocks["k3"].value', -1, "SCRIPTED", "v + 0.1", [("v", key, 'key_blocks["k2"].value')])
add_driver(key, 'key_blocks["k2"].value', -1, "AVERAGE", "", [("v", src, 'data.shape_keys.key_blocks["s1"].value')])
k5 = add_driver(key, 'key_blocks["k5"].value', -1, "SCRIPTED", "v", [("v", key, 'key_blocks["k1"].value')], False)
for x, y, it in [(-0.5, 0.0, "LINEAR"), (0.25, 1.8, "BEZIER"), (1.0, 0.2, "BEZIER")]:
    kp = k5.keyframe_points.insert(x, y)
    kp.interpolation = it
k5.extrapolation = "LINEAR"
k5.update()

# --- Drivers of every type and every expression function --------------------------------------------------------

const = empty("Const")
const["c"] = 0.7
drv = empty("Drv")
A = (mover, "location[0]")
B = (mover, "location[1]")
F = (mover, '["f"]')
C = (const, '["c"]')


def var(name, src):
    return (name, src[0], src[1])


def float_prop(name):
    drv[name] = 0.0
    drv.id_properties_ui(name).update(min=-1e6, max=1e6)


for kind in ("AVERAGE", "SUM", "MIN", "MAX"):
    float_prop(kind.lower())
    add_driver(drv, f'["{kind.lower()}"]', -1, kind, "", [var("a", A), var("f", F), var("c", C)])

EXPRESSIONS = {
    "e_arith": "-a * (b + 1) / 4 - -c + 2 * f",
    "e_minmax": "max(a, b) - min(a, b, 0.2) + abs(a) + clamp(b) + clamp(a, -0.5, 0.5)",
    "e_lerp": "lerp(a, b, f)",
    "e_pow": "pow(abs(a) + 0.5, b)",
    "e_power": "(abs(a) + 0.5) ** b",
    "e_smoothstep": "smoothstep(-1, 2, a)",
    "e_smoothstep2": "smoothstep(0.5, -0.5, b)",
    "e_exp": "exp(b * 0.3)",
    "e_log": "log(abs(a) + 1)",
    "e_log2": "log(abs(a) + 1, 2)",
    "e_sqrt": "sqrt(abs(b))",
    "e_sin": "sin(a * 2)",
    "e_cos": "cos(b)",
    "e_tan": "tan(f)",
    "e_asin": "asin(clamp(f, -1, 1))",
    "e_acos": "acos(clamp(b * 0.4, -1, 1))",
    "e_atan": "atan(a)",
    "e_atan2": "atan2(a, b)",
    "e_fmod": "fmod(a * 3.7, 1.3)",
    "e_fmod_neg": "fmod(-a * 3.7 - 0.2, 1.3)",
    "e_radians": "radians(a * 90)",
    "e_degrees": "degrees(b)",
    "e_floor": "floor(a * 2.5)",
    "e_ceil": "ceil(b * 2.5)",
    "e_trunc": "trunc(b * 2.5)",
    "e_round": "round(a * 2.5)",
    "e_int": "int(b * 2.5)",
    "e_frame": "frame * 0.5 + a",
    "e_compare": "(a > b) + (a <= 0.5) * 2 + (b == b) * 4 + (a != b) * 8",
    "e_ternary": "a if b > 0 else c",
    "e_logic": "(a > 0 and b > 0) + (a > 0 or b > 0) * 2 + (not a > 0) * 4",
    "e_pi": "pi * f + c",
    "e_div0": "a / (f - f)",
    "e_domain": "sqrt(b - 10)",
}
for name, expression in EXPRESSIONS.items():
    float_prop(name)
    add_driver(drv, f'["{name}"]', -1, "SCRIPTED", expression, [var("a", A), var("b", B), var("f", F), var("c", C)])
# A driver that fails (or that Python would run): what its property holds then.
for name in ("e_power", "e_div0", "e_domain"):
    drv[name] = 0.25

drv["int_drv"] = 0
add_driver(drv, '["int_drv"]', -1, "SCRIPTED", "a * 2.3", [var("a", A)])
drv["bool_drv"] = False
add_driver(drv, '["bool_drv"]', -1, "SCRIPTED", "a * 0.4", [var("a", A)])
float_prop("gen")
g = add_driver(drv, '["gen"]', -1, "AVERAGE", "", [var("a", A)]).modifiers[0]
g.coefficients = (0.5, 2.0)
float_prop("gen_add")
g = add_driver(drv, '["gen_add"]', -1, "AVERAGE", "", [var("a", A)]).modifiers[0]
g.poly_order = 2
g.coefficients = (0.1, 0.2, 0.3)
g.use_additive = True
float_prop("bone")
add_driver(drv, '["bone"]', -1, "SUM", "", [("l", rig, 'pose.bones["alpha"].location[1]'), ("s", rig, 'pose.bones["beta"].scale[0]')])
float_prop("chain")
add_driver(drv, '["chain"]', -1, "SCRIPTED", "x - 1", [("x", drv, '["sum"]')])
add_driver(raw, "scale", 2, "SCRIPTED", "frame * 0.1", [])
float_prop("xform")
add_driver(drv, '["xform"]', -1, "SCRIPTED", "x * 2", [("x", "TRANSFORMS", mover, "LOC_X", "WORLD_SPACE")])
float_prop("after_xform")
add_driver(drv, '["after_xform"]', -1, "SCRIPTED", "x + 1", [("x", drv, '["xform"]')])

cache = face.modifiers.new("frames", "MESH_CACHE")
keyed(face, 'modifiers["frames"].eval_frame', -1, [(1, 0.0), (10, 2.0e6), (20, -3.0)], ["LINEAR"] * 3)

# --- Camera, curve, material --------------------------------------------------------------------------------

cam_data = bpy.data.cameras.new("CamData")
cam = link(bpy.data.objects.new("Cam", cam_data))
keyed(cam_data, "lens", -1, [(1, 50.0), (10, 0.2), (20, 35.0)], ["LINEAR"] * 3)
keyed(cam_data, "clip_start", -1, [(1, 0.1), (20, 0.5)])
keyed(cam_data, "shift_x", -1, [(1, 0.0), (20, 12.0)], ["LINEAR"] * 2)
keyed(cam_data, "sensor_width", -1, [(1, 36.0), (20, 0.5)], ["LINEAR"] * 2)

cu = bpy.data.curves.new("WireData", "CURVE")
cu.dimensions = "3D"
sp = cu.splines.new("POLY")
sp.points.add(2)
wire = link(bpy.data.objects.new("Wire", cu))
for c in range(4):
    keyed(cu, "splines[0].points[1].co", c, [(1, 0.5 * c), (15, 1.0 + c), (30, -0.5)])
keyed(cu, "bevel_depth", -1, [(1, 0.0), (20, 0.3)])
bez = cu.splines.new("BEZIER")
for c in range(3):
    keyed(cu, "splines[1].bezier_points[0].handle_right", c, [(1, 0.5 * c), (15, 2.0 - c)])

mat = bpy.data.materials.new("Mat")
mat.use_nodes = True
face.data.materials.append(mat)
socket = mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"]
add_driver(mat.node_tree, socket.path_from_id("default_value"), -1, "SCRIPTED", "v * 2", [("v", key, 'key_blocks["k1"].value')])
# Properties with a range Blender does not clamp to on write: a material's colour keyed above 1 and below 0, a node
# group's sockets (a Value output, a Mix factor input of range [0, 1]) keyed past their ranges, a light's colour above
# 1 and its energy below 0.
for c in range(4):
    keyed(mat, "diffuse_color", c, [(1, 0.2), (20, 2.5), (30, -0.5)], ["LINEAR"] * 3)
grp = bpy.data.node_groups.new("Grp", "ShaderNodeTree")
grp.nodes.new("ShaderNodeValue").name = "Value"
mix = grp.nodes.new("ShaderNodeMix")
mix.name = "Mix"
mat.node_tree.nodes.new("ShaderNodeGroup").node_tree = grp
keyed(grp, grp.nodes["Value"].outputs[0].path_from_id("default_value"), -1, [(1, 0.5), (15, 7.0), (30, -3.0)], ["LINEAR"] * 3)
keyed(grp, mix.inputs[0].path_from_id("default_value"), -1, [(1, -1.0), (20, 2.0)], ["LINEAR"] * 2)
lamp_data = bpy.data.lights.new("LampData", "POINT")
link(bpy.data.objects.new("Lamp", lamp_data))
keyed(lamp_data, "energy", -1, [(1, 10.0), (20, -5.0)], ["LINEAR"] * 2)
for c in range(3):
    keyed(lamp_data, "color", c, [(1, 0.5), (20, 3.0), (30, -1.0)], ["LINEAR"] * 3)

# A Follow Path constraint's offset factor (soft range [0, 1]) keyed past it.
follower = empty("PathFollower")
follow_path = follower.constraints.new("FOLLOW_PATH")
follow_path.name = "Path"
follow_path.use_fixed_location = True
keyed(follower, 'constraints["Path"].offset_factor', -1, [(1, -0.5), (20, 1.5)], ["LINEAR"] * 2)

# --- Record ------------------------------------------------------------------------------------------------------

sc.frame_set(1)
scene_dump.dump(os.path.join(out, "props"))
dg = bpy.context.evaluated_depsgraph_get()


def owner_of(idb):
    if isinstance(idb, bpy.types.Key):
        return {"collection": "shape_keys", "name": idb.name, "embedded": None}
    if isinstance(idb, bpy.types.NodeTree) and idb.is_embedded_data:
        return {"collection": "materials", "name": mat.name, "embedded": "node_tree"}
    coll = {
        bpy.types.NodeTree: "node_groups",
        bpy.types.Light: "lights",
        bpy.types.Object: "objects",
        bpy.types.Key: "shape_keys",
        bpy.types.Camera: "cameras",
        bpy.types.Curve: "curves",
        bpy.types.Material: "materials",
    }
    for t, c in coll.items():
        if isinstance(idb, t):
            return {"collection": c, "name": idb.name, "embedded": None}
    raise RuntimeError(idb)


def evaluated(idb):
    if isinstance(idb, bpy.types.NodeTree) and idb.is_embedded_data:
        return mat.evaluated_get(dg).node_tree
    return idb.evaluated_get(dg)


def rna_info(idb, path):
    holder, prop = split(idb, path)
    if prop.startswith("["):
        v = holder[prop[2:-2]]
        ui = holder.id_properties_ui(prop[2:-2]).as_dict()
        t = "BOOLEAN" if isinstance(v, bool) else "INT" if isinstance(v, int) else "FLOAT"
        return {"type": t, "custom": True, "hard_min": ui.get("min"), "hard_max": ui.get("max")}
    p = holder.bl_rna.properties.get(prop)
    if p is None:
        return None
    info = {"type": p.type, "custom": False}
    if p.type in ("FLOAT", "INT"):
        info["hard_min"], info["hard_max"] = scene_dump.num(p.hard_min), scene_dump.num(p.hard_max)
    if p.type == "ENUM":
        info["items"] = {e.identifier: e.value for e in p.enum_items}
    return info


def read(idb, path, index):
    holder, prop = split(evaluated(idb), path)
    v = holder[prop[2:-2]] if prop.startswith("[") else getattr(holder, prop)
    if index >= 0 and not isinstance(v, (str, int, float, bool)):
        v = v[index]
    if isinstance(v, str):
        v = holder.bl_rna.properties[prop].enum_items[v].value
    return float(v)


entries = []
seen = set()
for idb in [mover, spinner, flags, raw, face, rig, src_me.shape_keys, key, drv, cam_data, cu, mat.node_tree, mat, grp, lamp_data, follower]:
    ad = idb.animation_data
    curves = list(ad.action.fcurves) if ad and ad.action else []
    curves += list(ad.drivers) if ad else []
    for fc in curves:
        ident = (idb.name, fc.data_path, fc.array_index)
        if ident in seen:
            continue
        seen.add(ident)
        try:
            idb.path_resolve(fc.data_path)
        except ValueError:
            entries.append({"owner": owner_of(idb), "path": fc.data_path, "index": fc.array_index, "resolves": False})
            continue
        holder, prop = split(idb, fc.data_path)
        arr = not prop.startswith("[") and getattr(holder.bl_rna.properties.get(prop), "is_array", False)
        entries.append(
            {
                "owner": owner_of(idb),
                "path": fc.data_path,
                "index": fc.array_index if arr else 0,
                "resolves": True,
                "rna": rna_info(idb, fc.data_path),
                "driver": None if fc.driver is None else {"expression": fc.driver.expression},
                "values": [],
                "_read": (idb, fc.data_path, fc.array_index if arr else -1),
                "_fc": fc,
            }
        )

mover_frames = []
for f in FRAMES:
    whole = math.floor(f)
    sc.frame_set(int(whole), subframe=f - whole)
    for e in entries:
        if e["resolves"]:
            e["values"].append(read(*e["_read"]))
    m = mover.evaluated_get(dg)
    mover_frames.append(
        {
            "matrix_world": [x for row in m.matrix_world for x in row],
            "matrix_basis": [x for row in m.matrix_basis for x in row],
            "location": list(m.location),
            "rotation_euler": list(m.rotation_euler),
        }
    )
for e in entries:
    e.pop("_read", None)
    fc = e.pop("_fc", None)
    if e.get("driver"):
        # Python drivers do not run in a factory-startup background Blender: whether this one ran.
        e["driver"]["is_valid"] = fc.driver.is_valid
        e["driver"]["is_simple_expression"] = fc.driver.is_simple_expression

# The hard ranges of the floats the store's table lists, by the struct they belong to.
STRUCTS = [
    ("objects", mover),
    ("pose_bones", alpha),
    ("constraints", turn),
    ("constraints", follow_path),
    ("modifiers", cache),
    ("cameras", cam_data),
    ("curves", cu),
    ("spline_points", sp.points[0]),
    ("bezier_points", bez.bezier_points[0]),
    ("lights", lamp_data),
    ("materials", mat),
    ("node_sockets", mix.inputs[0]),
]
ranges = []
for kind, struct in STRUCTS:
    for p in struct.bl_rna.properties:
        if p.type == "FLOAT" and not p.is_readonly:
            ranges.append([kind, p.identifier, scene_dump.num(p.hard_min), scene_dump.num(p.hard_max)])
with open(os.path.join(out, "props_expect.json"), "w") as fh:
    json.dump({"frames": FRAMES, "properties": entries, "mover": mover_frames, "ranges": ranges}, fh, indent=1)

# --- A cycle: two drivers reading each other ---------------------------------------------------------------------

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
a = empty("CycleA")
b = empty("CycleB")
a["x"] = 0.0
b["x"] = 0.0
add_driver(a, '["x"]', -1, "SCRIPTED", "v + 1", [("v", b, '["x"]')])
add_driver(b, '["x"]', -1, "SCRIPTED", "v * 2", [("v", a, '["x"]')])
scene_dump.dump(os.path.join(out, "cycle"))

# --- NLA: bones through scaled, repeated, held strips with an action on top; shape keys through a strip whose time
# is keyed as the stepped stage keys it ---------------------------------------------------------------------------

NLA_FRAMES = [-3.0, 1.0, 4.5, 10.0, 12.25, 17.0, 20.0, 21.3, 22.5, 23.7, 26.6, 31.0, 33.7, 40.0, 41.5, 47.0, 55.0, 70.0]


def new_action(name, id_root, curves):
    """An action of `curves`: (path, index, [(frame, value)], interpolation)."""
    act = bpy.data.actions.new(name)
    act.id_root = id_root
    for path, index, keys, interp in curves:
        fc = act.fcurves.new(path, index=index)
        for f, v in keys:
            fc.keyframe_points.insert(f, v).interpolation = interp
        fc.update()
    return act


def strip(track, name, start, action, **settings):
    st = track.strips.new(name, int(start), action)
    for k, v in settings.items():
        setattr(st, k, v)
    return st


def record(name, items, frames):
    """Dump the scene to OUTDIR/name and the values of `items` ((datablock, path, index or -1)) to name_expect.json."""
    global dg
    bpy.context.scene.frame_set(1)
    scene_dump.dump(os.path.join(out, name))
    dg = bpy.context.evaluated_depsgraph_get()
    entries = []
    for idb, path, index in items:
        entries.append(
            {
                "owner": owner_of(idb),
                "path": path,
                "index": max(index, 0),
                "resolves": True,
                "rna": rna_info(idb, path),
                "driver": None,
                "values": [],
                "_read": (idb, path, index),
            }
        )
    for f in frames:
        whole = math.floor(f)
        bpy.context.scene.frame_set(int(whole), subframe=f - whole)
        for e in entries:
            e["values"].append(read(*e["_read"]))
    for e in entries:
        e.pop("_read")
    with open(os.path.join(out, name + "_expect.json"), "w") as fh:
        json.dump({"frames": frames, "properties": entries}, fh, indent=1)


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, 60
arm = bpy.data.armatures.new("Rig2Data")
rig = link(bpy.data.objects.new("Rig2", arm))
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, head, tail, parent in [("root", (0, 0, 0), (0, 0, 1), None), ("arm", (0, 0, 1), (0, 0.5, 1.8), "root")]:
    b = arm.edit_bones.new(name)
    b.head, b.tail = head, tail
    if parent:
        b.parent = arm.edit_bones[parent]
bpy.ops.object.mode_set(mode="OBJECT")
R, A = 'pose.bones["root"]', 'pose.bones["arm"]'
walk = new_action(
    "Walk",
    "OBJECT",
    [
        (R + ".location", 0, [(1, 0.0), (6, 1.0), (11, 0.4)], "LINEAR"),
        (R + ".location", 1, [(1, -0.5), (11, 0.5)], "BEZIER"),
        (R + ".rotation_quaternion", 0, [(1, 1.0), (11, 0.8)], "LINEAR"),
        (R + ".rotation_quaternion", 3, [(1, 0.0), (11, 0.6)], "LINEAR"),
        (A + ".rotation_quaternion", 1, [(1, 0.0), (6, 0.5), (11, 0.2)], "BEZIER"),
        ("location", 2, [(1, 0.0), (11, 2.0)], "LINEAR"),
    ],
)
wave = new_action(
    "Wave",
    "OBJECT",
    [
        (A + ".rotation_quaternion", 0, [(1, 0.9), (5, 0.6), (9, 1.0)], "LINEAR"),
        (A + ".rotation_quaternion", 1, [(1, 0.1), (9, -0.3)], "LINEAR"),
        (A + ".rotation_quaternion", 2, [(1, 0.4), (9, 0.2)], "BEZIER"),
        (A + ".rotation_quaternion", 3, [(1, 0.0), (9, 0.1)], "LINEAR"),
        (R + ".location", 1, [(1, 0.3), (9, 1.3)], "LINEAR"),
        (R + ".scale", 0, [(1, 1.0), (9, 1.5)], "LINEAR"),
    ],
)
top = new_action("Top", "OBJECT", [(R + ".location", 0, [(15, 0.5), (35, -0.5)], "LINEAR"), (R + ".scale", 0, [(15, 2.0)], "LINEAR")])
ad = rig.animation_data_create()
t1 = ad.nla_tracks.new()
t1.name = "base"
strip(t1, "walk", 1, walk, scale=1.5, repeat=2.0, extrapolation="HOLD")
strip(t1, "wave", 40, wave, extrapolation="HOLD_FORWARD", blend_in=3.0)
t2 = ad.nla_tracks.new()
t2.name = "layer"
s2 = strip(t2, "wave_add", 10, wave, blend_type="ADD", extrapolation="NOTHING")
s2.use_animated_influence = True
s2.influence = 0.2
s2.keyframe_insert("influence", frame=10)
s2.influence = 0.9
s2.keyframe_insert("influence", frame=18)
# Custom properties (a float, an integer, a boolean) written by a strip that plays only on 20..30, blending in over 4
# frames: elsewhere they take their UI defaults; within the blend the integer and boolean are blended, then stored.
rig["cf"], rig["ci"], rig["cb"] = 0.9, 5, False
rig.id_properties_ui("cf").update(default=0.25)
rig.id_properties_ui("ci").update(default=3)
rig.id_properties_ui("cb").update(default=True)
props_act = new_action(
    "Props",
    "OBJECT",
    [
        ('["cf"]', 0, [(1, 0.5), (11, 1.5)], "LINEAR"),
        ('["ci"]', 0, [(1, 0.0), (11, 7.0)], "LINEAR"),
        ('["cb"]', 0, [(1, 0.0), (6, 1.0), (11, 0.0)], "LINEAR"),
    ],
)
t3 = ad.nla_tracks.new()
t3.name = "props"
strip(t3, "props", 20, props_act, extrapolation="NOTHING", blend_in=4.0)
ad.action = top
ad.action_blend_type = "COMBINE"
ad.action_influence = 0.5
items = [(rig, R + ".location", c) for c in range(3)]
items += [(rig, R + ".rotation_quaternion", c) for c in range(4)]
items += [(rig, A + ".rotation_quaternion", c) for c in range(4)]
items += [(rig, R + ".scale", 0), (rig, "location", 2)]
items += [(rig, '["cf"]', -1), (rig, '["ci"]', -1), (rig, '["cb"]', -1)]
record("nla_bones", items, NLA_FRAMES)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, 60
me = bpy.data.meshes.new("Face2Mesh")
me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
face2 = link(bpy.data.objects.new("Face2", me))
face2.shape_key_add(name="Basis")
for n in ("m1", "m2", "m3"):
    face2.shape_key_add(name=n, from_mix=False)
key2 = me.shape_keys
key2.name = "Face2Keys"
key2.key_blocks["m2"].value = 0.35  # stored: the NLA writes the default (0) where nothing plays
mouth = new_action(
    "Mouth",
    "KEY",
    [
        ('key_blocks["m1"].value', 0, [(1, 0.0), (8, 1.0), (21, 0.3)], "LINEAR"),
        ('key_blocks["m2"].value', 0, [(1, 0.6), (11, 0.1), (21, 0.8)], "CONSTANT"),
    ],
)
blink = new_action("Blink", "KEY", [('key_blocks["m3"].value', 0, [(1, 0.0), (3, 1.0), (5, 0.0)], "LINEAR")])
ad = key2.animation_data_create()
tk = ad.nla_tracks.new()
sm = strip(tk, "mouth", 5, mouth, extrapolation="HOLD")
# The stepped stage's clock: the strip's own time, linear from the action's start to its end, then a step held.
sm.use_animated_time = True
kp = sm.fcurves.find("strip_time").keyframe_points
kp.clear()
kp.add(2)
kp.foreach_set("co", [sm.frame_start, sm.action_frame_start, sm.frame_end, sm.action_frame_end])
kp.foreach_set("interpolation", [1, 1])
fc = sm.fcurves.find("strip_time")
fc.update()
step = fc.keyframe_points.insert(12.0, fc.evaluate(12.0))
step.interpolation = "CONSTANT"
fc.keyframe_points.insert(16.0, fc.evaluate(16.0)).interpolation = "LINEAR"
fc.update()
tb = ad.nla_tracks.new()
strip(tb, "blink", 8, blink, blend_type="ADD", scale=0.5, repeat=3.0, extrapolation="HOLD_FORWARD")
record("nla_keys", [(key2, f'key_blocks["{n}"].value', -1) for n in ("m1", "m2", "m3")], NLA_FRAMES)

print("anim cases written to", out)
