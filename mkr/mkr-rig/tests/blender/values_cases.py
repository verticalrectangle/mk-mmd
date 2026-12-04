"""Cases for `values`: small scenes built from nothing, dumped with mkmmd/blender/scene_dump.py, and Blender's values
read back from the evaluated datablocks on a dozen frames.

    bl -b --factory-startup --python mkr/mkr-rig/tests/blender/values_cases.py -- mkr/mkr-rig/tests/data/values

Writes per seed (one kept: the values are jittered, the scene the same) OUTDIR/scene_N/ (the scene file) and
OUTDIR/scene_N_expect.json: the frames and, per frame, every
object's `hide_render` and `matrix_world` (row-major), every armature's pose bone matrices, every shape key
datablock's block values, every camera's lens, shift_x, shift_y, sensor_width, clip_start, clip_end, every curve's
control points after keys and hooks (as `Object.to_curve(depsgraph, apply_modifiers=True)` gives them: a Bezier point
as left handle, point, right handle with `w` 1) and every animated constraint influence.

The scene (values jittered by the seed):
- empties with `hide_render` keyed (constant keys; a linear ramp 0 to 1; a value of 0.3 held) and one driven;
- a mesh whose shape keys are keyed past their slider range, muted and keyed, driven (`SCRIPTED` of a block of
  another key datablock, `AVERAGE` of an object's location), left as stored, and its reference block keyed; a second
  mesh's key datablock, not relative, with `eval_time` and a block keyed;
- a camera with keyed lens (dipping below 1), shift_x, clip_start (below its minimum), clip_end and sensor_width and
  a driven shift_y; a second camera as stored;
- curves: a poly (keyed `co` with `w`, a driven point, a hook to a keyed empty), a NURBS (keyed points and weights,
  a hook to a bone of a keyed armature, a hook with a falloff), a Bezier with free handles (keyed point and handles,
  a hook with a uniform falloff), and a curve object with a transform;
- constraint influences keyed (an object's and a pose bone's, one past 1) and driven.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py values` after it.
"""

import importlib.util
import json
import math
import os
import random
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
FRAMES = [-3, 1, 2, 5, 9, 10, 11, 14, 17, 21, 25, 33, 40, 48, 60]
CAMERA_FIELDS = ["lens", "shift_x", "shift_y", "sensor_width", "clip_start", "clip_end"]


def rows(m):
    return [x for row in m for x in row]


def build(seed):
    rnd = random.Random(seed)
    j = lambda a, b: rnd.uniform(a, b)  # noqa: E731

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

    def keys(fc, points, interp="LINEAR"):
        for f, v in points:
            k = fc.keyframe_points.insert(f, v)
            k.interpolation = interp
        return fc

    def fcurve(idb, path, index=0, group=None):
        ad = idb.animation_data or idb.animation_data_create()
        if ad.action is None:
            ad.action = bpy.data.actions.new(idb.name + "Action")
        return ad.action.fcurves.new(path, index=index)

    def single_prop(fc, name, id_type, idb, path):
        v = fc.driver.variables.new()
        v.name, v.type = name, "SINGLE_PROP"
        v.targets[0].id_type = id_type
        v.targets[0].id = idb
        v.targets[0].data_path = path
        return v

    # hide_render: constant keys, a linear ramp 0..1 over frames 1..21, a held 0.3, a driver.
    mover = empty("Mover", (0.0, 0.0, 0.0))
    keys(fcurve(mover, "location", 0), [(1, j(-1.0, -0.5)), (30, j(0.5, 1.0))])
    keys(fcurve(mover, "location", 1), [(1, 0.2), (48, j(1.5, 2.5))], "BEZIER")
    blinker = empty("Blinker", (1.0, 0.0, 0.0))
    keys(fcurve(blinker, "hide_render"), [(1, 0.0), (10, 1.0), (17, 0.0), (33, 1.0)], "CONSTANT")
    ramp = empty("Ramp", (2.0, 0.0, 0.0))
    keys(fcurve(ramp, "hide_render"), [(1, 0.0), (21, 1.0)])
    held = empty("Held", (3.0, 0.0, 0.0))
    keys(fcurve(held, "hide_render"), [(1, 0.3)])
    shown = empty("Shown", (4.0, 0.0, 0.0))
    shown.hide_render = True
    switched = empty("Switched", (5.0, 0.0, 0.0))
    fc = switched.driver_add("hide_render")
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "max(0, v)"
    single_prop(fc, "v", "OBJECT", mover, "location[0]")

    # Shape keys.
    me = bpy.data.meshes.new("PadData")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    pad = link(bpy.data.objects.new("Pad", me))
    basis = pad.shape_key_add(name="Basis")
    over = pad.shape_key_add(name="Over")
    over.slider_min, over.slider_max = -0.5, 1.25
    muted = pad.shape_key_add(name="Muted")
    muted.mute = True
    mirror = pad.shape_key_add(name="Mirror")
    mirror.slider_min, mirror.slider_max = -10.0, 10.0
    avg = pad.shape_key_add(name="Avg")
    still = pad.shape_key_add(name="Still")
    still.value = j(0.2, 0.6)
    key = me.shape_keys
    key.name = "PadKeys"
    keys(fcurve(key, 'key_blocks["Over"].value'), [(1, -1.0), (20, j(0.3, 0.6)), (40, 2.0)])
    keys(fcurve(key, 'key_blocks["Muted"].value'), [(1, 0.0), (30, j(0.6, 0.9))], "BEZIER")
    keys(fcurve(key, 'key_blocks["Basis"].value'), [(1, 0.25), (40, 0.75)])

    # The source of the mirror: another mesh's key, keyed.
    me2 = bpy.data.meshes.new("SourceData")
    me2.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    src = link(bpy.data.objects.new("Source", me2))
    src.shape_key_add(name="Basis")
    s_block = src.shape_key_add(name="Mirror")
    s_block.slider_max = 1.0
    skey = me2.shape_keys
    skey.name = "SourceKeys"
    skey.use_relative = False
    keys(fcurve(skey, 'key_blocks["Mirror"].value'), [(1, 0.0), (12, 1.0), (24, j(0.1, 0.4)), (48, 1.0)], "BEZIER")
    keys(fcurve(skey, "eval_time"), [(1, 0.0), (48, 20.0)])

    fc = mirror.driver_add("value")
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "v"
    single_prop(fc, "v", "KEY", skey, 'key_blocks["Mirror"].value')
    fc = avg.driver_add("value")
    fc.driver.type = "AVERAGE"
    single_prop(fc, "a", "OBJECT", mover, "location[0]")
    single_prop(fc, "b", "OBJECT", mover, "location[1]")

    # Cameras.
    lens = bpy.data.cameras.new("LensData")
    cam = link(bpy.data.objects.new("Cam", lens))
    cam.location = (0.0, -8.0, 2.0)
    lens.sensor_width = 32.0
    keys(fcurve(lens, "lens"), [(1, j(20.0, 40.0)), (14, 0.5), (25, 85.0)])
    keys(fcurve(lens, "shift_x"), [(1, 0.0), (48, j(-0.4, 0.4))], "BEZIER")
    keys(fcurve(lens, "clip_start"), [(1, 0.1), (20, -0.2), (40, 0.5)])
    keys(fcurve(lens, "clip_end"), [(1, 100.0), (48, 1000.0)], "CONSTANT")
    keys(fcurve(lens, "sensor_width"), [(1, 36.0), (33, 24.0)])
    fc = lens.driver_add("shift_y")
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "v * 0.25"
    single_prop(fc, "v", "OBJECT", mover, "location[1]")
    plain = bpy.data.cameras.new("PlainData")
    plain.lens, plain.shift_x, plain.shift_y, plain.clip_start, plain.clip_end = 70.0, 0.1, -0.2, 0.3, 300.0
    link(bpy.data.objects.new("Plain", plain)).location = (3.0, -6.0, 1.0)

    # An armature with a keyed bone: a hook's bone target, constraint influences.
    arm = bpy.data.armatures.new("RigData")
    rig = link(bpy.data.objects.new("Rig", arm))
    rig.location = (0.5, -0.25, 0.1)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    b = arm.edit_bones.new("root")
    b.head, b.tail = (0, 0, 0), (0, 0, 1)
    c = arm.edit_bones.new("arm")
    c.head, c.tail, c.parent = (0, 0, 1), (0, 1, 1.5), b
    bpy.ops.object.mode_set(mode="OBJECT")
    pb = rig.pose.bones["arm"]
    pb.rotation_mode = "XYZ"
    keys(fcurve(rig, 'pose.bones["arm"].rotation_euler', 0), [(1, 0.0), (48, j(1.0, 2.0))])
    keys(fcurve(rig, 'pose.bones["arm"].location', 2), [(1, 0.0), (30, j(0.2, 0.5))])
    lim = pb.constraints.new("LIMIT_ROTATION")
    lim.name = "Limit"
    lim.use_limit_x, lim.max_x = True, 0.8
    keys(fcurve(rig, 'pose.bones["arm"].constraints["Limit"].influence'), [(1, 0.0), (20, 1.4), (40, j(0.2, 0.5))])
    cl = pb.constraints.new("COPY_LOCATION")
    cl.name = "Follow"
    cl.target = mover
    fc = rig.driver_add('pose.bones["arm"].constraints["Follow"].influence')
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "abs(v) * 0.5"
    single_prop(fc, "v", "OBJECT", mover, "location[0]")
    watcher = empty("Watcher", (0.0, 3.0, 0.0))
    dt = watcher.constraints.new("DAMPED_TRACK")
    dt.name = "Look"
    dt.target = mover
    keys(fcurve(watcher, 'constraints["Look"].influence'), [(1, 1.0), (25, j(0.1, 0.4))], "BEZIER")

    # Curves.
    def curve_object(name, data, loc, rot=(0.0, 0.0, 0.0)):
        cu = bpy.data.curves.new(data, "CURVE")
        cu.dimensions = "3D"
        o = link(bpy.data.objects.new(name, cu))
        o.location, o.rotation_euler = loc, rot
        return o, cu

    # Poly: keyed `co` (w too), a driven point, a hook to a keyed empty.
    poly, pcu = curve_object("Poly", "PolyData", (0.3, 0.0, -0.2), (0.2, 0.0, 0.5))
    sp = pcu.splines.new("POLY")
    sp.points.add(4)
    for i, p in enumerate(sp.points):
        p.co = (i, j(-0.2, 0.2), 0.1 * i, 1.0)
    for f, v in [(1, None), (25, (2.0, 1.0, 0.2, 0.5))]:
        if v is not None:
            sp.points[2].co = v
        sp.points[2].keyframe_insert("co", frame=f)
    fc = pcu.driver_add("splines[0].points[4].co", 1)
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "v * 2"
    single_prop(fc, "v", "OBJECT", mover, "location[1]")
    handle = empty("Handle", (1.0, 0.0, 0.1))
    keys(fcurve(handle, "location", 2), [(1, 0.1), (40, j(1.0, 2.0))])
    keys(fcurve(handle, "rotation_euler", 0), [(1, 0.0), (40, 0.7)])
    hook = poly.modifiers.new("Grab", "HOOK")
    hook.object = handle
    hook.vertex_indices_set([1, 2])
    hook.center = (1.0, 0.0, 0.1)
    hook.matrix_inverse = Matrix.Translation((-1.0, 0.0, -0.1))
    hook.strength = j(0.6, 0.9)

    # NURBS: keyed points and weights, a hook to a bone, a hook with a falloff.
    nurbs, ncu = curve_object("Nurbs", "NurbsData", (-1.0, 2.0, 0.0))
    sp = ncu.splines.new("NURBS")
    sp.points.add(5)
    sp.order_u = 3
    for i, p in enumerate(sp.points):
        p.co = (0.5 * i, math.sin(i), j(-0.3, 0.3), 1.0)
    sp.points[1].keyframe_insert("co", index=3, frame=1)
    sp.points[1].co[3] = 3.0
    sp.points[1].keyframe_insert("co", index=3, frame=30)
    sp.points[4].keyframe_insert("co", frame=5)
    sp.points[4].co = (2.5, -1.0, 1.0, 1.0)
    sp.points[4].keyframe_insert("co", frame=33)
    sp.points[3].keyframe_insert("weight", frame=1)
    sp.points[3].weight = 0.4
    sp.points[3].keyframe_insert("weight", frame=40)
    sp.points[3].keyframe_insert("radius", frame=1)
    to_bone = nurbs.modifiers.new("Bone", "HOOK")
    to_bone.object, to_bone.subtarget = rig, "arm"
    to_bone.vertex_indices_set([0, 1, 5])
    to_bone.matrix_inverse = Matrix.Translation((-0.5, 0.25, -1.1))
    soft = nurbs.modifiers.new("Soft", "HOOK")
    soft.object = handle
    soft.vertex_indices_set([2, 3, 4])
    soft.center = (1.0, 0.5, 0.0)
    soft.falloff_type, soft.falloff_radius = "SMOOTH", 2.5
    soft.matrix_inverse = Matrix.Translation((-1.0, 0.0, -0.1))

    # Bezier: free handles, keyed point and handles, a hook with a uniform falloff.
    bez, bcu = curve_object("Bez", "BezData", (0.0, -2.0, 0.5), (0.0, 0.0, -0.4))
    sp = bcu.splines.new("BEZIER")
    sp.bezier_points.add(2)
    for i, bp in enumerate(sp.bezier_points):
        bp.handle_left_type = bp.handle_right_type = "FREE"
        bp.co = (i, 0.0, 0.0)
        bp.handle_left = (i - 0.3, -0.2, 0.0)
        bp.handle_right = (i + 0.3, 0.2, j(-0.1, 0.1))
    bp = sp.bezier_points[1]
    for f, d in [(1, 0.0), (21, 0.6)]:
        bp.co = (1.0, d, d * 0.5)
        bp.handle_left = (0.7, d - 0.2, 0.0)
        bp.handle_right = (1.3, d + 0.2, -d)
        for prop in ("co", "handle_left", "handle_right"):
            bp.keyframe_insert(prop, frame=f)
    wide = bez.modifiers.new("Wide", "HOOK")
    wide.object = mover
    wide.vertex_indices_set([0, 1, 2, 3, 4, 5, 6, 7, 8])
    wide.center = (1.0, 0.0, 0.0)
    wide.falloff_type, wide.falloff_radius, wide.use_falloff_uniform = "LINEAR", 3.0, True
    wide.matrix_inverse = Matrix.Diagonal((1.5, 1.0, 0.8, 1.0))
    wide.strength = 0.5
    return sc


def dump_values(sc, path):
    objects = list(sc.objects)
    curves = [o for o in objects if o.type == "CURVE"]
    cameras = [o for o in objects if o.type == "CAMERA"]
    armatures = [o for o in objects if o.type == "ARMATURE"]
    keys = [k for k in bpy.data.shape_keys]
    infl = []
    for o in objects:
        ad = o.animation_data
        if ad is None:
            continue
        paths = [fc.data_path for fc in ad.action.fcurves] if ad.action else []
        paths += [fc.data_path for fc in ad.drivers]
        for p in paths:
            if p.endswith(".influence") and "constraints[" in p and p not in [x[1] for x in infl if x[0] is o]:
                infl.append((o, p))
    doc = {
        "frames": FRAMES,
        "objects": [o.name for o in objects],
        "armatures": [{"name": o.name, "bones": [b.name for b in o.pose.bones]} for o in armatures],
        "shape_keys": [{"name": k.name, "blocks": [b.name for b in k.key_blocks]} for k in keys],
        "cameras": [o.name for o in cameras],
        "curves": [o.name for o in curves],
        "influences": [{"owner": o.name, "path": p} for o, p in infl],
        "per_frame": [],
    }
    for f in FRAMES:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        e = {o.name: o.evaluated_get(dg) for o in objects}
        fr = {
            "hide_render": [e[o.name].hide_render for o in objects],
            "matrix_world": [rows(e[o.name].matrix_world) for o in objects],
            "bones": [[rows(pb.matrix) for pb in e[o.name].pose.bones] for o in armatures],
            "shape_keys": [[b.value for b in k.evaluated_get(dg).key_blocks] for k in keys],
            "cameras": [[getattr(e[o.name].data, n) for n in CAMERA_FIELDS] for o in cameras],
            "curves": [],
            "influences": [e[o.name].path_resolve(p) for o, p in infl],
        }
        for o in curves:
            cu = e[o.name].to_curve(dg, apply_modifiers=True)
            pts = []
            for s in cu.splines:
                if s.type == "BEZIER":
                    for bp in s.bezier_points:
                        pts += [[*bp.handle_left, 1.0], [*bp.co, 1.0], [*bp.handle_right, 1.0]]
                else:
                    pts += [list(p.co) for p in s.points]
            e[o.name].to_curve_clear()
            fr["curves"].append(pts)
        doc["per_frame"].append(fr)
    with open(path, "w") as fh:
        json.dump(doc, fh)


for seed in (1,):
    sc = build(seed)
    scene_dump.dump(os.path.join(out, f"scene_{seed}"))
    dump_values(sc, os.path.join(out, f"scene_{seed}_expect.json"))
print("VALUES CASES WRITTEN", out)
