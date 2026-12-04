"""Cases for mkr-rig's `shapes` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python shapes_cases.py -- OUTDIR

- `shape_keys.json`: shape key blocks whose values are keyed past their slider range, and driven past it: the curve's
  (or the driver's) value, the slider range and the block's value Blender evaluates on the frame.
- `drivers_<seed>_<frame>.json`: drivers of every type (`SCRIPTED` with random arithmetic of its variables, `AVERAGE`,
  `SUM`, `MIN`, `MAX`) with variables `SINGLE_PROP`, `TRANSFORMS` (every channel, rotation mode and space),
  `ROTATION_DIFF`, `LOC_DIFF` on random animated objects (parented or not, every rotation mode, negative scales) and
  pose bones, each driving a custom property of a holder object; read back from the evaluated holder after a frame
  change, with every target's state on that frame (from the evaluated objects).

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py shapes` after it.
"""

import json
import math
import os
import random
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)

ROTATION_MODES = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "QUATERNION", "AXIS_ANGLE"]
CHANNELS = ["LOC_X", "LOC_Y", "LOC_Z", "ROT_W", "ROT_X", "ROT_Y", "ROT_Z", "SCALE_X", "SCALE_Y", "SCALE_Z", "SCALE_AVG"]
DRIVER_ROTATIONS = ["AUTO", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "QUATERNION", "SWING_TWIST_X", "SWING_TWIST_Y", "SWING_TWIST_Z"]
SPACES = ["WORLD_SPACE", "TRANSFORM_SPACE", "LOCAL_SPACE"]
KEY_FRAMES = (1, 20)


def rows(m):
    return [x for row in m for x in row]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = True


def random_transform(rng, owner, big=False):
    owner.location = [rng.uniform(-2, 2) for _ in range(3)]
    span = 7.0 if big else math.pi
    owner.rotation_euler = [rng.uniform(-span, span) for _ in range(3)]
    q = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(x * x for x in q))
    owner.rotation_quaternion = [x / n for x in q]
    owner.rotation_axis_angle = [rng.uniform(-4, 4)] + [rng.gauss(0, 1) for _ in range(3)]
    owner.scale = [rng.choice([-1, 1]) * rng.uniform(0.4, 1.8) if rng.random() < 0.2 else rng.uniform(0.4, 1.8) for _ in range(3)]


def build_scene(rng):
    reset()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 30
    link = scene.collection.objects.link
    objects = []
    for n in range(7):
        ob = bpy.data.objects.new(f"ob{n}", None)
        link(ob)
        ob.rotation_mode = rng.choice(ROTATION_MODES)
        if n >= 3 and rng.random() < 0.8:
            ob.parent = rng.choice(objects)
            inv = [rng.uniform(-1, 1) for _ in range(16)]
            from mathutils import Euler, Matrix, Vector

            ob.matrix_parent_inverse = Matrix.LocRotScale(
                Vector(inv[:3]), Euler(inv[3:6]), Vector([1 + 0.5 * x for x in inv[6:9]])
            )
        if rng.random() < 0.3:
            ob.delta_location = [rng.uniform(-1, 1) for _ in range(3)]
            ob.delta_rotation_euler = [rng.uniform(-1, 1) for _ in range(3)]
        objects.append(ob)
    arm_data = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("rig", arm_data)
    link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    names = []
    for n in range(5):
        eb = arm_data.edit_bones.new(f"b{n}")
        eb.head = [rng.uniform(-1, 1) for _ in range(3)]
        eb.tail = [h + rng.uniform(-1, 1) for h in eb.head]
        eb.roll = rng.uniform(-3, 3)
        if n in (1, 2, 4):
            eb.parent = arm_data.edit_bones[f"b{n - 1}"]
            eb.use_connect = n == 2
        names.append(eb.name)
    bpy.ops.object.mode_set(mode="OBJECT")
    bones = []
    for name in names:
        pb = arm.pose.bones[name]
        pb.rotation_mode = rng.choice(ROTATION_MODES)
        bones.append(pb)
    source = bpy.data.objects.new("source", None)
    link(source)
    holder = bpy.data.objects.new("holder", None)
    link(holder)
    # Two poses keyed: the frames between them interpolate.
    for frame in KEY_FRAMES:
        for owner in objects + [arm] + bones:
            random_transform(rng, owner, big=owner in bones or rng.random() < 0.5)
            for path in ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"):
                owner.keyframe_insert(path, frame=frame)
        source["val"] = rng.uniform(-3, 3)
        source.keyframe_insert('["val"]', frame=frame)
    return objects, arm, bones, source, holder


def random_target(rng, var_target, objects, arm, bones):
    if rng.random() < 0.5:
        var_target.id = rng.choice(objects)
        var_target.bone_target = ""
        return
    var_target.id = arm
    var_target.bone_target = rng.choice(bones).name


def random_expression(rng, names, depth=0):
    r = rng.random()
    if depth > 2 or r < 0.3:
        return rng.choice(names) if rng.random() < 0.7 else f"{rng.uniform(-3, 3):.3f}"
    sub = lambda: random_expression(rng, names, depth + 1)  # noqa: E731
    if r < 0.45:
        return f"({sub()} {rng.choice('+-*')} {sub()})"
    if r < 0.55:
        return f"{sub()} / (abs({sub()}) + 1.5)"
    if r < 0.62:
        return f"-{sub()}"
    if r < 0.72:
        return f"{rng.choice(['min', 'max'])}({sub()}, {sub()})"
    if r < 0.8:
        return f"abs({sub()})"
    if r < 0.9:
        return f"clamp({sub()}, {rng.uniform(-3, 0):.2f}, {rng.uniform(0, 3):.2f})"
    return f"clamp({sub()})"


def add_driver(rng, holder, index, objects, arm, bones, source):
    prop = f"p{index}"
    holder[prop] = 0.0
    fc = holder.driver_add(f'["{prop}"]')
    while fc.modifiers:
        fc.modifiers.remove(fc.modifiers[0])
    driver = fc.driver
    driver.type = rng.choice(["SCRIPTED", "SCRIPTED", "AVERAGE", "SUM", "MIN", "MAX"])
    names = []
    for v in range(rng.randint(1, 3)):
        var = driver.variables.new()
        var.name = f"v{v}"
        names.append(var.name)
        var.type = rng.choice(["SINGLE_PROP", "TRANSFORMS", "TRANSFORMS", "TRANSFORMS", "ROTATION_DIFF", "LOC_DIFF"])
        if var.type == "SINGLE_PROP":
            var.targets[0].id_type = "OBJECT"
            var.targets[0].id = source
            var.targets[0].data_path = '["val"]'
        elif var.type == "TRANSFORMS":
            t = var.targets[0]
            random_target(rng, t, objects, arm, bones)
            t.transform_type = rng.choice(CHANNELS)
            t.rotation_mode = rng.choice(DRIVER_ROTATIONS)
            t.transform_space = rng.choice(SPACES)
        else:
            # Two different targets: Blender's ROTATION_DIFF of one rotation with itself is 32-bit noise.
            a, b = var.targets
            random_target(rng, a, objects, arm, bones)
            random_target(rng, b, objects, arm, bones)
            while (a.id, a.bone_target) == (b.id, b.bone_target):
                random_target(rng, b, objects, arm, bones)
            for t in var.targets:
                t.transform_space = rng.choice(SPACES)
    driver.expression = random_expression(rng, names) if rng.random() < 0.8 else names[0]
    return prop, fc


def target_state(t, dg):
    ob = t.id.evaluated_get(dg)
    if t.bone_target:
        pb = ob.pose.bones[t.bone_target]
        bone = pb.bone
        parent = None
        if pb.parent:
            parent = [rows(pb.parent.matrix), rows(pb.parent.bone.matrix_local)]
        return {
            "bone": True,
            "armature_world": rows(ob.matrix_world),
            "pose": rows(pb.matrix),
            "rest": rows(bone.matrix_local),
            "parent": parent,
            "basis": rows(pb.matrix_basis),
            "location": list(pb.location),
            "rotation_mode": pb.rotation_mode,
            "euler": list(pb.rotation_euler),
            "inherits_fully": bone.use_inherit_rotation and bone.inherit_scale == "FULL" and bone.use_local_location,
        }
    parent = None
    if ob.parent:
        parent = rows(ob.parent.matrix_world @ ob.matrix_parent_inverse)
    return {
        "bone": False,
        "world": rows(ob.matrix_world),
        "parent": parent,
        "basis": rows(ob.matrix_basis),
        "location": list(ob.location),
        "rotation_mode": ob.rotation_mode,
        "euler": list(ob.rotation_euler),
    }


def variable_case(var, dg):
    case = {"name": var.name, "type": var.type}
    if var.type == "SINGLE_PROP":
        t = var.targets[0]
        case["value"] = float(t.id.evaluated_get(dg).path_resolve(t.data_path))
    elif var.type == "TRANSFORMS":
        t = var.targets[0]
        case["target"] = target_state(t, dg)
        case["transform_type"] = t.transform_type
        case["rotation_mode"] = t.rotation_mode
        case["transform_space"] = t.transform_space
    else:
        case["targets"] = [{"target": target_state(t, dg), "transform_space": t.transform_space} for t in var.targets]
    return case


def driver_cases(seed):
    rng = random.Random(seed)
    objects, arm, bones, source, holder = build_scene(rng)
    drivers = [add_driver(rng, holder, n, objects, arm, bones, source) for n in range(70)]
    for frame in (11, 25):
        bpy.context.scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        held = holder.evaluated_get(dg)
        cases = []
        for prop, fc in drivers:
            d = fc.driver
            cases.append(
                {
                    "type": d.type,
                    "expression": d.expression,
                    "valid": d.is_valid,
                    "variables": [variable_case(v, dg) for v in d.variables],
                    "value": float(held[prop]),
                }
            )
        with open(os.path.join(OUT, f"drivers_{seed}_{frame}.json"), "w") as f:
            json.dump({"frame": frame, "drivers": cases}, f)


def shape_key_cases(seed):
    rng = random.Random(seed)
    reset()
    scene = bpy.context.scene
    mesh = bpy.data.meshes.new("m")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    ob = bpy.data.objects.new("m", mesh)
    scene.collection.objects.link(ob)
    source = bpy.data.objects.new("source", None)
    scene.collection.objects.link(source)
    ob.shape_key_add(name="Basis")
    blocks = []
    for n in range(40):
        kb = ob.shape_key_add(name=f"k{n}")
        lo, hi = sorted([rng.uniform(-10, 1), rng.uniform(0, 10)])
        kb.slider_min, kb.slider_max = lo, max(hi, lo + 0.1)
        driven = n % 4 == 3
        if driven:
            source[f"s{n}"] = 0.0
            for frame in KEY_FRAMES:
                source[f"s{n}"] = rng.uniform(-12, 12)
                source.keyframe_insert(f'["s{n}"]', frame=frame)
            fc = kb.driver_add("value")
            while fc.modifiers:
                fc.modifiers.remove(fc.modifiers[0])
            var = fc.driver.variables.new()
            var.targets[0].id = source
            var.targets[0].data_path = f'["s{n}"]'
            fc.driver.type = "SUM"
        blocks.append((kb, driven))
    key = mesh.shape_keys
    action = bpy.data.actions.new("keys")
    key.animation_data_create().action = action
    for kb, driven in blocks:
        if driven:
            continue
        fc = action.fcurves.new(f'key_blocks["{kb.name}"].value')
        for frame in KEY_FRAMES:
            fc.keyframe_points.insert(frame, rng.uniform(-12, 12))
    cases = []
    for frame in (1, 7, 15, 20):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = key.evaluated_get(dg)
        src = source.evaluated_get(dg)
        for kb, driven in blocks:
            if driven:
                given = float(src[f"s{kb.name[1:]}"])
            else:
                given = action.fcurves.find(f'key_blocks["{kb.name}"].value').evaluate(frame)
            cases.append(
                {
                    "frame": frame,
                    "driven": driven,
                    "given": given,
                    "slider_min": kb.slider_min,
                    "slider_max": kb.slider_max,
                    "value": evaluated.key_blocks[kb.name].value,
                }
            )
    with open(os.path.join(OUT, "shape_keys.json"), "w") as f:
        json.dump(cases, f)


shape_key_cases(7)
for seed in (1, 2, 3):
    driver_cases(seed)
