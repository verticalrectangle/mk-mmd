"""Cases for mkr-rig's `ribbonmesh` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python ribbonmesh_cases.py -- OUTDIR

A ribbon's surface is a geometry node tree on an edge-only centre line (mkmmd/blender/build/ribbon_nodes.py). Each
family runs one node at a time on a poly spline made by Mesh to Curve from a random chain of points (a mesh of
vertices joined in order, with point attributes `f` a float and `v` a vector), and reads the result back through
Curve to Mesh (no profile: one vertex a curve point, in order) or, for the sweep, the mesh itself:

- `trim`: Trim Curve, mode FACTOR, at random (start, end) pairs (ends at 0 and 1, start past end, outside [0, 1]);
- `resample`: Resample Curve, mode COUNT, 2 to 90 points;
- `subdivide`: Subdivide Curve with a cut count per point (an INT attribute `c`), and with 5 cuts on chosen points;
- `frames`: the curve's Normal and Tangent (minimum twist, its default) and its Spline Parameter length and Spline
  Length, stored as attributes; then Set Curve Tilt from a float attribute and the tilted Normal; chains with a
  vertical first segment, a straight run, a sharp turn;
- `sweep`: Set Curve Tilt and Set Curve Radius from attributes, Curve to Mesh with a circle profile (RESOLUTION 3 to
  20, its point positions stored as `pv`, scaled across x) shaded smooth: positions, vertex normals, faces, loop
  triangles;
- `tree_<style>`: the whole ribbon tree (`ribbon_nodes.tree`, imported from the worktree this file sits in) on a
  random centre line (`mk_f` across the line, `mk_w`, `mk_s`) at random (Grow, Tail, Thick).

Per case: the input points and attributes, the settings, and Blender's evaluated mesh. Numbers are float32 written
with 9 significant digits (they read back to the same bits). One file a family, `<family>.json`; the tree's, one a
centre line and some of its runs, `tree_<style>_<line><a|b|c|d>.json` (each under 300 KB).

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py ribbonmesh` after it.
"""

import json
import math
import os
import random
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, WT)


def r9(x):
    return float(f"{x:.9g}")


def v9(v):
    return [r9(x) for x in v]


def chain(rng, n, step=0.05, turn=0.6, start=None):
    """A random wandering chain of n points about `step` apart."""
    p = [rng.uniform(-0.3, 0.3) for _ in range(3)]
    d = [rng.gauss(0, 1) for _ in range(3)] if start is None else list(start)
    out = []
    for _ in range(n):
        out.append(list(p))
        d = [x + rng.gauss(0, turn) for x in d]
        k = step * rng.uniform(0.2, 1.8) / math.sqrt(sum(x * x for x in d))
        p = [a + b * k for a, b in zip(p, d)]
    return out


def as_f32(P):
    """The points as Blender keeps them (a mesh's float32 coordinates)."""
    me = bpy.data.meshes.new("tmp")
    me.from_pydata(P, [], [])
    out = [v9(v.co) for v in me.vertices]
    bpy.data.meshes.remove(me)
    return out


def mesh_obj(P, attrs):
    me = bpy.data.meshes.new("c")
    me.from_pydata(P, [(i, i + 1) for i in range(len(P) - 1)], [])
    for name, (dt, vals) in attrs.items():
        a = me.attributes.new(name, dt, "POINT")
        key = "vector" if dt == "FLOAT_VECTOR" else "value"
        for d, v in zip(a.data, vals):
            setattr(d, key, v)
    ob = bpy.data.objects.new("c", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def read_attrs(me, names):
    out = {}
    for a in me.attributes:
        if a.name not in names:
            continue
        if a.data_type == "FLOAT_VECTOR":
            out[a.name] = [v9(d.vector) for d in a.data]
        elif a.data_type == "FLOAT":
            out[a.name] = [r9(d.value) for d in a.data]
        else:
            out[a.name] = [d.value for d in a.data]
    return out


class G:
    """A small geometry node tree."""

    def __init__(self):
        nt = bpy.data.node_groups.new("t", "GeometryNodeTree")
        nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.nt = nt
        self.gi = self.node("NodeGroupInput")
        self.go = self.node("NodeGroupOutput")

    def node(self, kind, ins=None, **attrs):
        n = self.nt.nodes.new(kind)
        for a, v in attrs.items():
            setattr(n, a, v)
        for k, v in (ins or {}).items():
            s = n.inputs[k]
            if hasattr(v, "is_output"):
                self.nt.links.new(v, s)
            else:
                s.default_value = v
        return n

    def attr(self, name, dt="FLOAT"):
        return self.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=dt).outputs["Attribute"]

    def store(self, geo, name, val, dt="FLOAT"):
        return self.node("GeometryNodeStoreNamedAttribute", {"Geometry": geo, "Name": name, "Value": val},
                         data_type=dt, domain="POINT").outputs["Geometry"]

    def curve(self):
        return self.node("GeometryNodeMeshToCurve", {"Mesh": self.gi.outputs[0]}).outputs["Curve"]

    def points_out(self, cu):
        self.nt.links.new(self.node("GeometryNodeCurveToMesh", {"Curve": cu}).outputs["Mesh"], self.go.inputs[0])


def evaluate(ob, nt, names, inputs=None, full=False):
    md = ob.modifiers.new("g", "NODES")
    md.node_group = nt
    for k, v in (inputs or {}).items():
        md[k] = v
    ob.update_tag()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    r = {"position": [v9(v.co) for v in me.vertices], "attrs": read_attrs(me, names)}
    if full:
        me.calc_loop_triangles()
        assert len(me.vertices) == 0 or me.normals_domain == "POINT", me.normals_domain
        r["normals"] = [v9(n.vector) for n in me.vertex_normals]
        r["faces"] = [list(p.vertices) for p in me.polygons]
        r["triangles"] = [list(t.vertices) for t in me.loop_triangles]
        r["materials"] = [t.material_index for t in me.loop_triangles]
    ev.to_mesh_clear()
    ob.modifiers.remove(md)
    return r


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def base(rng, n, **kw):
    P = as_f32(chain(rng, n, **kw))
    A = {"f": ("FLOAT", [r9(rng.uniform(-1, 1)) for _ in P]),
         "v": ("FLOAT_VECTOR", [v9([rng.uniform(-1, 1) for _ in range(3)]) for _ in P])}
    return P, A


def record(P, A):
    return {"points": P, "attrs": {k: v[1] for k, v in A.items()}}


def write(family, cases):
    path = os.path.join(OUT, f"{family}.json")
    with open(path, "w") as fh:
        json.dump({"family": family, "cases": cases}, fh, separators=(",", ":"))
    print(family, len(cases), os.path.getsize(path))


rng = random.Random(20261204)

# ---------------------------------------------------------------------------------------------------- trim
cases = []
for ci in range(7):
    P, A = base(rng, rng.randint(2, 30))
    ob = mesh_obj(P, A)
    pairs = [(0.0, 1.0), (-0.3, 1.4), (0.4, 0.2), (0.3, 0.3)] + [
        tuple(sorted((rng.random(), rng.random()))) for _ in range(10)] + [
        (0.0, rng.random()), (rng.random(), 1.0), (rng.random(), None)]
    for s, e in pairs:
        if e is None:
            e = s + rng.choice([1e-6, 2e-6, 1e-5, 1e-3])
        s, e = r9(s), r9(e)
        g = G()
        g.points_out(g.node("GeometryNodeTrimCurve", {"Curve": g.curve(), 2: s, 3: e}, mode="FACTOR").outputs[0])
        out = evaluate(ob, g.nt, ("f", "v"))
        bpy.data.node_groups.remove(g.nt)
        cases.append(dict(record(P, A), start=s, end=e, out=out))
    bpy.data.objects.remove(ob)
write("trim", cases)

# ---------------------------------------------------------------------------------------------------- resample
cases = []
for ci in range(10):
    P, A = base(rng, rng.randint(2, 30))
    ob = mesh_obj(P, A)
    for count in sorted({2, 3, rng.randint(2, 10), rng.randint(10, 90), rng.randint(10, 90)}):
        g = G()
        g.points_out(g.node("GeometryNodeResampleCurve", {"Curve": g.curve(), "Count": count}, mode="COUNT").outputs[0])
        out = evaluate(ob, g.nt, ("f", "v"))
        bpy.data.node_groups.remove(g.nt)
        cases.append(dict(record(P, A), count=count, out=out))
    bpy.data.objects.remove(ob)
write("resample", cases)

# ---------------------------------------------------------------------------------------------------- subdivide
cases = []
for ci in range(12):
    P, A = base(rng, rng.randint(2, 25))
    if ci % 2:
        cuts = [rng.choice([0, 5]) for _ in P]
    else:
        cuts = [rng.randint(0, 7) for _ in P]
    A["c"] = ("INT", cuts)
    ob = mesh_obj(P, A)
    g = G()
    g.points_out(g.node("GeometryNodeSubdivideCurve", {"Curve": g.curve(), "Cuts": g.attr("c", "INT")}).outputs[0])
    out = evaluate(ob, g.nt, ("f", "v"))
    bpy.data.node_groups.remove(g.nt)
    cases.append(dict(record(P, A), out=out))
    bpy.data.objects.remove(ob)
write("subdivide", cases)


# ---------------------------------------------------------------------------------------------------- frames
def frames_tree(tilt):
    g = G()
    cu = g.curve()
    cu = g.store(cu, "nrm", g.node("GeometryNodeInputNormal").outputs[0], "FLOAT_VECTOR")
    cu = g.store(cu, "tan", g.node("GeometryNodeInputTangent").outputs[0], "FLOAT_VECTOR")
    cu = g.store(cu, "par", g.node("GeometryNodeSplineParameter").outputs["Length"])
    cu = g.store(cu, "len", g.node("GeometryNodeSplineLength").outputs["Length"])
    if tilt:
        cu = g.node("GeometryNodeSetCurveTilt", {"Curve": cu, "Tilt": g.attr("f")}).outputs[0]
        cu = g.store(cu, "tnrm", g.node("GeometryNodeInputNormal").outputs[0], "FLOAT_VECTOR")
    g.points_out(cu)
    return g.nt


cases = []
for ci in range(14):
    kind = ["random", "random", "random", "up", "down", "straight", "turn"][ci % 7]
    n = rng.randint(3, 40)
    if kind == "up":
        P, A = base(rng, n, start=(0.0, 0.0, 1.0), turn=0.3)
        P[1] = [P[0][0], P[0][1], P[1][2]]
    elif kind == "down":
        P, A = base(rng, n, start=(0.0, 0.0, -1.0), turn=0.3)
        P[1] = [P[0][0], P[0][1], P[1][2]]
    elif kind == "straight":
        P, A = base(rng, n, turn=0.0)
    elif kind == "turn":
        P, A = base(rng, n)
        P[n // 2 + 1] = [2 * a - b for a, b in zip(P[n // 2], P[n // 2 - 1])]
        P[n // 2 + 1] = [a + 0.001 * rng.uniform(-1, 1) for a in P[n // 2 + 1]]
    else:
        P, A = base(rng, n)
    P = as_f32(P)
    A["f"] = ("FLOAT", [r9(rng.uniform(-3.2, 3.2)) for _ in P])
    ob = mesh_obj(P, A)
    nt = frames_tree(True)
    out = evaluate(ob, nt, ("nrm", "tan", "par", "len", "tnrm"))
    bpy.data.node_groups.remove(nt)
    cases.append(dict(record(P, A), kind=kind, out=out))
    bpy.data.objects.remove(ob)
write("frames", cases)

# ---------------------------------------------------------------------------------------------------- sweep
cases = []
for ci in range(10):
    P, A = base(rng, rng.randint(2, 14))
    A["f"] = ("FLOAT", [r9(rng.uniform(-3.2, 3.2)) for _ in P])
    A["r"] = ("FLOAT", [r9(rng.uniform(0.002, 0.05)) for _ in P])
    resolution = [3, 4, 6, 10, 12, 20, 7, 10, 20, 12][ci]
    aspect = r9(rng.choice([1.0, rng.uniform(0.2, 1.0), rng.uniform(1.0, 2.0)]))
    ob = mesh_obj(P, A)
    g = G()
    cu = g.node("GeometryNodeSetCurveTilt", {"Curve": g.curve(), "Tilt": g.attr("f")}).outputs[0]
    cu = g.node("GeometryNodeSetCurveRadius", {"Curve": cu, "Radius": g.attr("r")}).outputs[0]
    circle = g.node("GeometryNodeCurvePrimitiveCircle", {"Resolution": resolution, "Radius": 1.0},
                    mode="RADIUS").outputs["Curve"]
    circle = g.store(circle, "pv", g.node("GeometryNodeInputPosition").outputs[0], "FLOAT_VECTOR")
    prof = g.node("GeometryNodeTransform", {"Geometry": circle, "Scale": (aspect, 1.0, 1.0)}).outputs[0]
    m = g.node("GeometryNodeCurveToMesh", {"Curve": cu, "Profile Curve": prof}).outputs["Mesh"]
    m = g.node("GeometryNodeSetShadeSmooth", {"Geometry": m}).outputs[0]
    g.nt.links.new(m, g.go.inputs[0])
    out = evaluate(ob, g.nt, ("pv",), full=True)
    bpy.data.node_groups.remove(g.nt)
    cases.append(dict(record(P, A), resolution=resolution, aspect=aspect, out=out))
    bpy.data.objects.remove(ob)
write("sweep", cases)

# ---------------------------------------------------------------------------------------------------- tree
from mkmmd.blender.build import ribbon_nodes as RN  # noqa: E402


def centre_line(rng, n, step):
    """A ribbon-like centre line: a smooth path about `step` apart, `mk_f` across it, `mk_w` near 1, `mk_s` its
    arc length."""
    P = as_f32(chain(rng, n, step=step, turn=0.15))
    F, W, S = [], [], []
    s = 0.0
    up = unit([rng.gauss(0, 1) for _ in range(3)])
    for i, p in enumerate(P):
        q = P[min(i + 1, n - 1)] if i < n - 1 else p
        o = P[i - 1] if i == n - 1 else p
        t = unit([a - b for a, b in zip(q, o)])
        up = unit([a + 0.2 * rng.gauss(0, 1) for a in up])
        k = sum(a * b for a, b in zip(up, t))
        F.append(v9(unit([a - k * b for a, b in zip(up, t)])))
        W.append(r9(rng.uniform(0.6, 1.2)))
        if i:
            s += math.dist(p, P[i - 1])
        S.append(r9(s))
    return P, {"mk_f": ("FLOAT_VECTOR", F), "mk_w": ("FLOAT", W), "mk_s": ("FLOAT", S)}


STYLES = {"crayon": 1, "toothpaste": 5, "neon": 1, "halo": 1}
for style, nmat in STYLES.items():
    mats = [bpy.data.materials.new(f"m{style}{i}") for i in range(nmat)]
    for ci in range(4):
        cases = []
        w = rng.uniform(0.008, 0.04)
        spacing = min(0.01, w / 4.0)
        half = 0.5 * w * (rng.uniform(1.5, 3.0) if style == "halo" else 1.0)
        aspect = 1.0 if style == "halo" else rng.uniform(0.3, 1.0)
        if style == "halo":
            spacing *= 2.0
        P, A = centre_line(rng, rng.randint(8, 18), rng.uniform(0.004, 0.012))
        ob = mesh_obj(P, A)
        for m in mats:
            ob.data.materials.append(m)
        nt = RN.tree(f"mk_ribbon_case_{style}_{ci}", style, half, aspect, spacing, mats)
        ids = RN.inputs(nt)
        runs = [(1.0, 0.0, 1.0), (0.5, 0.5, 1.0), (0.4, 0.4 - 5e-7, 1.0)] + [
            (*sorted((rng.random(), rng.random()), reverse=True), rng.uniform(0.3, 1.6)) for _ in range(3)] + [
            (rng.uniform(0.02, 0.2), 0.0, rng.uniform(0.5, 1.5)), (1.0, rng.uniform(0.8, 0.99), 1.0)]
        for grow, tail, thick in runs:
            grow, tail, thick = r9(grow), r9(tail), r9(thick)
            md_inputs = {ids["Grow"]: grow, ids["Tail"]: tail, ids["Thick"]: thick}
            out = evaluate(ob, nt, ("mk_pv",), md_inputs, full=True)
            cases.append(dict(record(P, A), style=style, half=half, aspect=aspect, spacing=spacing, cap=1.0,
                              resolution=RN.RESOLUTION[style], cap_cuts=RN.CAP_CUTS, materials=nmat,
                              grow=grow, tail=tail, thick=thick, out=out))
        bpy.data.node_groups.remove(nt)
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        per = 2 if nmat > 1 else 4                         # runs a file (each under 300 KB)
        for part in range(0, len(cases), per):
            write(f"tree_{style}_{ci}{'abcd'[part // per]}", cases[part:part + per])
