"""Cases for mkr-rig's `curve` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python curve_cases.py -- OUTDIR

Curve objects (poly, NURBS with weights, Bezier with free handles; several splines each; moving and scaled, some
negatively) with some point coordinates keyed and Hook modifiers on random points, hooked to moving empties and to a
posed, moving bone, with random strengths, centres, inverse matrices and every falloff but `CURVE` (radius 0 too,
uniform or not). Per curve and frame (`curves_<seed>_<frame>.json`): the stored points, the keyed channels' values on
the frame, the object's and the hooks' targets' matrices, and the points Blender evaluates: read from
`object.evaluated_get(depsgraph).to_curve(depsgraph, apply_modifiers=True)` (the evaluated object's `data` holds the
points before its modifiers; `to_curve` with modifiers gives them after the hooks, before tessellation).

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py curve` after it.
"""

import json
import os
import random
import sys

import bpy
from mathutils import Euler, Matrix, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)

FALLOFFS = ["NONE", "CONSTANT", "LINEAR", "SMOOTH", "SPHERE", "ROOT", "SHARP", "INVERSE_SQUARE"]
KEY_FRAMES = (1, 20)


def rows(m):
    return [x for row in m for x in row]


def rvec(rng, s=1.0):
    return [rng.uniform(-s, s) for _ in range(3)]


def animate(rng, owner, negative=False):
    for frame in KEY_FRAMES:
        owner.location = rvec(rng, 2)
        owner.rotation_euler = rvec(rng, 3)
        owner.scale = [rng.uniform(0.5, 1.5) * (-1 if negative and i == 0 else 1) for i in range(3)]
        for path in ("location", "rotation_euler", "scale"):
            owner.keyframe_insert(path, frame=frame)


def make_curve(rng, n, link):
    cu = bpy.data.curves.new(f"c{n}", "CURVE")
    cu.dimensions = "3D"
    kinds = []
    for s in range(rng.randint(1, 3)):
        kind = rng.choice(["POLY", "NURBS", "BEZIER"])
        sp = cu.splines.new(kind)
        count = rng.randint(2, 6)
        if kind == "BEZIER":
            sp.bezier_points.add(count - 1)
            for p in sp.bezier_points:
                p.handle_left_type = p.handle_right_type = "FREE"
                p.co = rvec(rng, 2)
                p.handle_left = [c + d for c, d in zip(p.co, rvec(rng, 0.5))]
                p.handle_right = [c + d for c, d in zip(p.co, rvec(rng, 0.5))]
        else:
            sp.points.add(count - 1)
            for p in sp.points:
                p.co = rvec(rng, 2) + [rng.uniform(0.5, 2) if kind == "NURBS" else 1.0]
        kinds.append(kind)
    ob = bpy.data.objects.new(f"c{n}", cu)
    link(ob)
    return ob


def channels(cu):
    """Every keyable coordinate channel: (data path, spline, point, field, axis)."""
    out = []
    for s, sp in enumerate(cu.splines):
        if sp.type == "BEZIER":
            for p in range(len(sp.bezier_points)):
                for field in ("co", "handle_left", "handle_right"):
                    for a in range(3):
                        out.append((f"splines[{s}].bezier_points[{p}].{field}", s, p, field, a))
        else:
            for p in range(len(sp.points)):
                for a in range(4 if sp.type == "NURBS" else 3):
                    out.append((f"splines[{s}].points[{p}].co", s, p, "co", a))
    return out


def stored(cu):
    out = []
    for sp in cu.splines:
        if sp.type == "BEZIER":
            out.append(
                {
                    "bezier": [
                        {"handle_left": list(p.handle_left), "co": list(p.co), "handle_right": list(p.handle_right)}
                        for p in sp.bezier_points
                    ]
                }
            )
        else:
            out.append({"points": [list(p.co) for p in sp.points]})
    return out


def vertex_count(cu):
    return sum(3 * len(sp.bezier_points) if sp.type == "BEZIER" else len(sp.points) for sp in cu.splines)


def cases(seed):
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    link = scene.collection.objects.link
    empties = []
    for n in range(4):
        e = bpy.data.objects.new(f"e{n}", None)
        link(e)
        animate(rng, e, negative=n == 3)
        empties.append(e)
    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n in range(3):
        eb = arm.data.edit_bones.new(f"b{n}")
        eb.head = rvec(rng)
        eb.tail = [h + d for h, d in zip(eb.head, rvec(rng))]
        if n:
            eb.parent = arm.data.edit_bones[f"b{n - 1}"]
    bpy.ops.object.mode_set(mode="OBJECT")
    animate(rng, arm)
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        animate(rng, pb)
    curves = []
    for n in range(8):
        ob = make_curve(rng, n, link)
        animate(rng, ob, negative=n % 4 == 3)
        if n % 3 == 2:
            ob.parent = rng.choice(empties)
        cu = ob.data
        chans = channels(cu)
        keyed = rng.sample(chans, min(len(chans), rng.randint(3, 12)))
        action = bpy.data.actions.new(f"a{n}")
        cu.animation_data_create().action = action
        fcurves = []
        for path, s, p, field, a in keyed:
            fc = action.fcurves.find(path, index=a) or action.fcurves.new(path, index=a)
            for frame in KEY_FRAMES:
                fc.keyframe_points.insert(frame, rng.uniform(0.5, 2) if a == 3 else rng.uniform(-2, 2))
            fcurves.append((fc, s, p, field, a))
        total = vertex_count(cu)
        hooks = []
        for h in range(rng.randint(1, 3)):
            md = ob.modifiers.new(f"h{h}", "HOOK")
            if rng.random() < 0.4:
                md.object = arm
                md.subtarget = rng.choice(arm.pose.bones).name
            else:
                md.object = rng.choice(empties)
            md.vertex_indices_set(sorted(rng.sample(range(total), rng.randint(1, total))))
            md.matrix_inverse = Matrix.LocRotScale(Vector(rvec(rng, 2)), Euler(rvec(rng, 3)), Vector([rng.uniform(0.5, 1.5) for _ in range(3)]))
            md.center = rvec(rng, 2)
            md.strength = rng.choice([1.0, rng.uniform(0, 1)])
            md.falloff_type = rng.choice(FALLOFFS)
            md.falloff_radius = rng.choice([0.0, rng.uniform(0.5, 6)])
            md.use_falloff_uniform = rng.random() < 0.5
            hooks.append(md)
        curves.append((ob, stored(cu), fcurves, hooks))
    for frame in (11, 25):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        out = []
        for ob, base, fcurves, hooks in curves:
            ev = ob.evaluated_get(dg)
            hook_cases = []
            for md in hooks:
                target = md.object.evaluated_get(dg)
                m = target.matrix_world
                if md.subtarget:
                    m = m @ target.pose.bones[md.subtarget].matrix
                hook_cases.append(
                    {
                        "subtarget": md.subtarget,
                        "parented": ob.parent is not None,
                        "vertex_indices": list(md.vertex_indices),
                        "target": rows(m),
                        "matrix_inverse": rows(md.matrix_inverse),
                        "center": list(md.center),
                        "strength": md.strength,
                        "falloff_type": md.falloff_type,
                        "falloff_radius": md.falloff_radius,
                        "use_falloff_uniform": md.use_falloff_uniform,
                    }
                )
            result = ev.to_curve(dg, apply_modifiers=True)
            out.append(
                {
                    "splines": base,
                    "keys": [
                        {"spline": s, "point": p, "field": field, "axis": a, "value": fc.evaluate(frame)}
                        for fc, s, p, field, a in fcurves
                    ],
                    "matrix_world": rows(ev.matrix_world),
                    "hooks": hook_cases,
                    "evaluated": stored(result),
                }
            )
            ev.to_curve_clear()
        with open(os.path.join(OUT, f"curves_{seed}_{frame}.json"), "w") as f:
            json.dump({"frame": frame, "curves": out}, f)


for seed in (1, 2, 3):
    cases(seed)
