"""Cases for mkr-rig's `curvemesh` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python curvemesh_cases.py -- OUTDIR

Random curve objects with a round bevel (poly and NURBS splines, open and closed, one to three splines a curve) at
awkward values: two points, collinear points, a sharp fold, a zero-length segment, a tangent straight up or down,
weights, radii, tilt, resolution 1 to 12, bevel resolution 0 to 4, caps on and off, minimum and Z-up twist. Per
case: the curve as the scene dump writes it (`curve`: name, type, props, splines with their props and points), the
frame's control points (`points`, spline after spline, `(x, y, z, w)`), `bevel_depth`, and Blender's evaluated
mesh (`object.evaluated_get(depsgraph).to_mesh()`): vertex positions, vertex normals (its normals domain is
POINT), loop triangles (their vertices) and each triangle's material index. One file a family,
`<family>.json`.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py curvemesh` after it.
"""

import json
import math
import os
import random
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
SIMPLE = {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"}


def generic(rna):
    """Every simple property, as the scene dump writes it (a float array as a list, an enum flag set as a list, a
    datablock as {id_type, name} or None)."""
    out = {}
    for p in rna.bl_rna.properties:
        if p.identifier == "rna_type":
            continue
        v = getattr(rna, p.identifier)
        if p.type == "POINTER":
            t = p.fixed_type
            while t is not None and t.identifier != "ID":
                t = t.base
            if t is not None:
                out[p.identifier] = None if v is None else {"id_type": type(v).__name__.upper(), "name": v.name}
            continue
        if p.type not in SIMPLE:
            continue
        if p.type == "ENUM" and p.is_enum_flag:
            v = sorted(v)
        elif getattr(p, "array_length", 0):
            v = list(v)
        out[p.identifier] = v
    return out


def record(cu):
    return {
        "name": cu.name, "type": cu.bl_rna.identifier, "shape_keys": None, "props": generic(cu), "custom": {},
        "splines": [{"type": s.type, "props": generic(s), "bezier_points": [],
                     "points": [{"co": list(p.co), "radius": p.radius, "tilt": p.tilt, "weight": p.weight_softbody}
                                for p in s.points]} for s in cu.splines],
    }


def r9(x):
    return float(f"{x:.9g}")


def mesh(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    assert me.normals_domain == "POINT", me.normals_domain
    out = {"vertices": [[r9(x) for x in v.co] for v in me.vertices],
           "normals": [[r9(x) for x in n.vector] for n in me.vertex_normals],
           "triangles": [list(t.vertices) for t in me.loop_triangles],
           "materials": [t.material_index for t in me.loop_triangles],
           "bound_box": [[r9(min(v[a] for v in ev.bound_box)) for a in range(3)],
                         [r9(max(v[a] for v in ev.bound_box)) for a in range(3)]]}
    ev.to_mesh_clear()
    return out


def make(name, settings, splines):
    """A curve object: `settings` the curve's, `splines` [(type, props, points [(x, y, z, w, radius, tilt)])]."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    for k, v in settings.items():
        setattr(cu, k, v)
    for kind, props, pts in splines:
        s = cu.splines.new(kind)
        s.points.add(len(pts) - 1)
        for p, q in zip(s.points, pts):
            p.co = q[:4]
            p.radius = q[4]
            p.tilt = q[5]
        for k, v in props.items():
            setattr(s, k, v)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    case = {"name": name, "curve": record(cu),
            "points": [[r9(x) for x in p.co] for s in cu.splines for p in s.points],
            "bevel_depth": cu.bevel_depth}
    case.update(mesh(ob))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return case


def walk(rng, n, step=0.4, turn=1.0):
    """A random wandering polyline of n points."""
    p = [rng.uniform(-0.5, 0.5) for _ in range(3)]
    d = [rng.gauss(0, 1) for _ in range(3)]
    out = []
    for _ in range(n):
        out.append(list(p))
        d = [x + rng.gauss(0, turn) for x in d]
        k = step * rng.uniform(0.3, 1.5) / math.sqrt(sum(x * x for x in d))
        p = [a + b * k for a, b in zip(p, d)]
    return out


def points(rng, pos, weights=False, radii=False, tilt=False):
    return [p + [rng.uniform(0.3, 3.0) if weights else 1.0, rng.uniform(0.2, 2.0) if radii else 1.0,
                 rng.uniform(-3.0, 3.0) if tilt else 0.0] for p in pos]


def settings(rng, caps=None, twist="MINIMUM"):
    return {"bevel_depth": rng.uniform(0.02, 0.15), "bevel_resolution": rng.randint(0, 4),
            "use_fill_caps": rng.random() < 0.6 if caps is None else caps, "twist_mode": twist,
            "resolution_u": rng.randint(1, 12)}


def nurbs_props(rng, n, cyclic=False):
    order = rng.randint(2, min(6, max(2, n)))
    res = rng.randint(1, 12)
    if not cyclic and res * (n - 1) < 2:
        res = 2
    return {"order_u": order, "use_endpoint_u": (not cyclic) and rng.random() < 0.5, "use_cyclic_u": cyclic,
            "resolution_u": res}


def family_poly(rng):
    out = []
    for i in range(14):
        n = [2, 2, 3][i] if i < 3 else rng.randint(3, 9)
        pos = walk(rng, n)
        out.append(make(f"poly{i}", settings(rng), [("POLY", {}, points(rng, pos, radii=i % 2 == 0, tilt=i % 3 != 0))]))
    pos = [[0.1 * k, 0.05, -0.2] for k in range(5)]                                     # collinear
    out.append(make("collinear", settings(rng, caps=True), [("POLY", {}, points(rng, pos, tilt=True))]))
    pos = [[0, 0, 0], [0.6, 0.1, 0.0], [0.05, 0.18, 0.02], [0.3, -0.4, 0.3]]             # a sharp fold, ~165 degrees
    out.append(make("fold", settings(rng, caps=True), [("POLY", {}, points(rng, pos, radii=True))]))
    for up, name in ((1, "up"), (-1, "down")):                                           # a tangent along +-Z
        pos = [[0.1, 0.2, 0.0], [0.1, 0.2, 0.5 * up], [0.3, 0.1, 0.9 * up]]
        out.append(make(name, settings(rng, caps=True), [("POLY", {}, points(rng, pos))]))
    return out


def family_nurbs(rng, cases):
    out = []
    for i in cases:
        n = rng.randint(2, 9) if i > 1 else [2, 3][i]
        pos = walk(rng, n)
        props = nurbs_props(rng, n)
        if i in (2, 3):
            props["resolution_u"] = 1 if n > 2 else 2
        if i == 4:
            props["resolution_u"] = 12
        out.append(make(f"nurbs{i}", settings(rng),
                        [("NURBS", props, points(rng, pos, weights=i % 2 == 1, radii=i % 3 == 0, tilt=i % 4 != 0))]))
    return out


def family_cyclic(rng):
    out = []
    for i in range(10):
        n = rng.randint(3, 8)
        pos = walk(rng, n, turn=2.0)
        kind = "POLY" if i < 5 else "NURBS"
        props = {"use_cyclic_u": True} if kind == "POLY" else nurbs_props(rng, n, cyclic=True)
        out.append(make(f"cyclic{i}", settings(rng, caps=True), [(kind, props, points(rng, pos, weights=kind == "NURBS",
                                                                                      radii=True, tilt=True))]))
    return out


def family_splines(rng):
    """Two or three splines a curve, of mixed kinds."""
    out = []
    for i in range(6):
        splines = []
        for _ in range(rng.randint(2, 3)):
            n = rng.randint(2, 6)
            pos = walk(rng, n)
            if rng.random() < 0.5:
                splines.append(("POLY", {"use_cyclic_u": rng.random() < 0.3 and n > 2}, points(rng, pos, tilt=True)))
            else:
                splines.append(("NURBS", nurbs_props(rng, n, cyclic=rng.random() < 0.3 and n > 2),
                                points(rng, pos, weights=True, radii=True)))
        out.append(make(f"splines{i}", settings(rng, caps=False), splines))
    return out


def family_degenerate(rng):
    """Zero-length segments (a point repeated, or as near as Blender merges), resolutions apart."""
    out = []
    pos = walk(rng, 5)
    pos.insert(2, list(pos[2]))
    out.append(make("repeat", settings(rng, caps=True), [("POLY", {}, points(rng, pos, tilt=True))]))
    pos = walk(rng, 5)
    pos.insert(0, list(pos[0]))
    out.append(make("repeat_first", settings(rng, caps=True), [("POLY", {}, points(rng, pos, radii=True))]))
    pos = walk(rng, 5)
    pos.append(list(pos[-1]))
    out.append(make("repeat_last", settings(rng, caps=True), [("POLY", {}, points(rng, pos))]))
    pos = walk(rng, 6)
    pos[3] = [pos[2][0] + 4e-7, pos[2][1], pos[2][2] - 3e-7]
    out.append(make("near", settings(rng, caps=True), [("POLY", {}, points(rng, pos))]))
    pos = walk(rng, 5)
    pos.insert(2, list(pos[2]))
    pos.insert(2, list(pos[2]))
    out.append(make("nurbs_repeat", settings(rng, caps=True),
                    [("NURBS", {"order_u": 3, "resolution_u": 3}, points(rng, pos))]))
    pos = walk(rng, 5)
    pos.insert(3, list(pos[3]))
    out.append(make("cyclic_repeat", settings(rng, caps=True), [("POLY", {"use_cyclic_u": True}, points(rng, pos))]))
    pos = walk(rng, 6)
    s = settings(rng)
    s["resolution_u"] = 3
    out.append(make("resolutions", s, [("NURBS", {"order_u": 4, "resolution_u": 7}, points(rng, pos, weights=True))]))
    s = settings(rng)
    s["render_resolution_u"] = 9
    out.append(make("render_resolution", s, [("NURBS", {"order_u": 3, "resolution_u": 2}, points(rng, walk(rng, 5)))]))
    return out


def family_zup(rng):
    out = []
    for i in range(6):
        n = rng.randint(2, 7)
        pos = walk(rng, n)
        if i < 3:
            sp = ("POLY", {"use_cyclic_u": i == 2}, points(rng, pos, tilt=True))
        else:
            sp = ("NURBS", nurbs_props(rng, n, cyclic=i == 5), points(rng, pos, weights=True, tilt=True))
        out.append(make(f"zup{i}", settings(rng, twist="Z_UP"), [sp]))
    return out


def family_collapsed(rng):
    """Splines whose points all fall together (within the merge distance of each other): Blender makes one ring
    there without faces; a spline of one point makes nothing. Exact repeats, points spread under the merge distance
    (which point the ring is at), radii apart (which point's radius), tilt, caps, NURBS, cyclic, Z-up, and a collapsed
    spline beside a whole one (where its ring goes in the vertex order)."""
    out = []
    at = [0.3, -0.2, 1.5]

    def same(n, radius=1.0, tilt=0.0, w=1.0):
        return [at + [w, radius, tilt] for _ in range(n)]

    out.append(make("poly3", {"bevel_depth": 0.01, "bevel_resolution": 1}, [("POLY", {}, same(3))]))
    out.append(make("poly1", {"bevel_depth": 0.01, "bevel_resolution": 1}, [("POLY", {}, same(1))]))
    out.append(make("poly4_r2", {"bevel_depth": 0.05, "bevel_resolution": 2}, [("POLY", {}, same(4, radius=2.0))]))
    out.append(make("tilt", {"bevel_depth": 0.02, "bevel_resolution": 1}, [("POLY", {}, same(3, tilt=0.7))]))
    out.append(make("caps", {"bevel_depth": 0.02, "bevel_resolution": 3, "use_fill_caps": True},
                    [("POLY", {}, same(3))]))
    out.append(make("nurbs4", {"bevel_depth": 0.02, "bevel_resolution": 1},
                    [("NURBS", {"order_u": 3, "resolution_u": 4}, same(4, w=1.0))]))
    out.append(make("cyclic", {"bevel_depth": 0.03, "bevel_resolution": 0}, [("POLY", {"use_cyclic_u": True}, same(3))]))
    out.append(make("zup", {"bevel_depth": 0.03, "bevel_resolution": 2, "twist_mode": "Z_UP"}, [("POLY", {}, same(2))]))
    radii = [p[:4] + [r, p[5]] for p, r in zip(same(3), (0.5, 1.5, 3.0))]
    out.append(make("radii", {"bevel_depth": 0.04, "bevel_resolution": 1}, [("POLY", {}, radii)]))
    for name, offs in (("spread_up", [0, 3e-7, 6e-7, 8e-7]), ("spread_down", [0, -3e-7, -6e-7, -8e-7])):
        pts = [[at[0] + d, at[1] - d, at[2] + d, 1.0, 1.0 + i, 0.0] for i, d in enumerate(offs)]
        out.append(make(name, {"bevel_depth": 0.05, "bevel_resolution": 1}, [("POLY", {}, pts)]))
    whole = points(rng, walk(rng, 4))
    out.append(make("then_whole", {"bevel_depth": 0.02, "bevel_resolution": 1},
                    [("POLY", {}, same(3)), ("POLY", {}, whole)]))
    out.append(make("whole_then", {"bevel_depth": 0.02, "bevel_resolution": 1},
                    [("POLY", {}, whole), ("POLY", {}, same(3))]))
    out.append(make("between", {"bevel_depth": 0.02, "bevel_resolution": 2},
                    [("POLY", {}, whole), ("POLY", {}, same(2, radius=1.3)), ("NURBS", {"order_u": 3}, points(rng, walk(rng, 4)))]))
    out.append(make("far", {"bevel_depth": 0.002, "bevel_resolution": 2},
                    [("POLY", {}, [[120.25, -431.5, 17.75, 1.0, 1.0, 0.0]] * 3)]))
    return out


def family_ties(rng):
    """Caps at height ties: straight two-point tubes along the axes and diagonals (a symmetric ring), bevel
    resolutions 0 to 4, at the origin and far out (float32 rounding), tilted and not: Blender's triangulation of a cap
    whose sweep meets vertices at one height."""
    out = []
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (1, 0, 1), (0, 1, -1),
            (1, 1, 1)]
    for i, d in enumerate(dirs):
        for res in range(5):
            for far in (False, True):
                o = [120.25, -431.5, 17.75] if far else [0.0, 0.0, 0.0]
                tilt = [0.0, math.pi / 4, 0.3][(i + res) % 3]
                pts = [o + [1.0, 1.0, tilt], [o[a] + 0.37 * d[a] for a in range(3)] + [1.0, 1.0, tilt]]
                depth = 0.002 if far else 0.05
                out.append(make(f"tie{i}_r{res}{'_far' if far else ''}",
                                {"bevel_depth": depth, "bevel_resolution": res, "use_fill_caps": True},
                                [("POLY", {}, pts)]))
    return out


FAMILIES = {"poly": family_poly, "nurbs": lambda rng: family_nurbs(rng, range(8)),
            "nurbs_more": lambda rng: family_nurbs(rng, range(8, 16)), "cyclic": family_cyclic,
            "splines": family_splines, "degenerate": family_degenerate, "zup": family_zup,
            "collapsed": family_collapsed, "ties": family_ties}
ONLY = sys.argv[sys.argv.index("--") + 2:]       # `-- OUTDIR [FAMILY ...]`: those alone (each seeded by its place)

for seed, (name, fn) in enumerate(FAMILIES.items()):
    if ONLY and name not in ONLY:
        continue
    cases = fn(random.Random(1000 + seed))
    with open(os.path.join(OUT, f"{name}.json"), "w") as fh:
        json.dump({"blender": bpy.app.version_string, "cases": cases}, fh, separators=(",", ":"))
    print(name, len(cases), os.path.getsize(os.path.join(OUT, f"{name}.json")))
