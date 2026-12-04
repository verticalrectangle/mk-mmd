"""Cases for `mkr-rig`'s `follow_path` module (a curve's path and the Follow Path constraint).

Run: bl -b --factory-startup --python follow_path_cases.py -- OUTDIR

Writes OUTDIR/{poly,bezier,nurbs,constraint,special}.json. Each case is one curve object with one spline or more
(`splines`: type, cyclic, resolution, order, endpoint/bezier knots, tilt/radius interpolation and the control points
with their handles and handle types, weights, tilts and radii), the curve's settings by their RNA names, the curve object's world
matrix, the points Blender tessellates the curve into (`tess`: its evaluated mesh without bevel, object space), and
evaluations: the constraint's settings, the curve's `eval_time` (a keyed one gives the key's value on that frame),
the owner's world matrix before the constraint and after it (`expected`), at influence 1. Matrices are 16 numbers,
row-major.

Families: `poly`, `bezier`, `nurbs`: open and cyclic, straight and sharply bent, tilted and radius-varying splines,
the curve's settings that do not change the path (`use_path`, `use_path_follow`, `use_stretch`, `use_deform_bounds`,
`use_radius`, `path_duration` in the fixed mode, bevel) set at random; factors 0, 1, on the tessellated points,
between them, below 0 and above 1 (the time mode); Follow Curve and Curve Radius on. `constraint`: every forward and
up axis, Follow Curve and Curve Radius on and off, the fixed and the time mode (`offset`, `path_duration`,
`use_path_clamp`, a keyed `eval_time`), random owner and curve world matrices (rotated, non-uniformly and negatively
scaled). `special`: vertical directions, a repeated point, two splines, `Z_UP` twist, tilts of more than a turn
between points, NURBS of high order and of every knot kind (one Blender makes no path of). Seeded.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py follow_path` after it.
"""

import json
import os
import random
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)
sc = bpy.context.scene

FORWARD = ["FORWARD_X", "FORWARD_Y", "FORWARD_Z", "TRACK_NEGATIVE_X", "TRACK_NEGATIVE_Y", "TRACK_NEGATIVE_Z"]
UP = ["UP_X", "UP_Y", "UP_Z"]
INTERP = ["LINEAR", "CARDINAL", "BSPLINE", "EASE"]
CURVE_KEYS = ["twist_mode", "twist_smooth", "dimensions", "path_duration", "eval_time", "use_path_clamp", "use_path",
              "use_path_follow", "use_stretch", "use_deform_bounds", "use_radius"]
CON_KEYS = ["use_fixed_location", "offset_factor", "offset", "use_curve_follow", "forward_axis", "up_axis",
            "use_curve_radius"]


def rows(m):
    return [float("%.9g" % x) for r in m for x in r]


def vec(v):
    return [float("%.9g" % x) for x in v]


def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    for cu in list(bpy.data.curves):
        bpy.data.curves.remove(cu)


def rnd_vec(r=2.0):
    return Vector([rng.uniform(-r, r) for _ in range(3)])


def rand_matrix(scale=True):
    q = Quaternion([rng.gauss(0, 1) for _ in range(4)])
    q.normalize()
    if scale:
        s = Vector([rng.uniform(0.4, 1.8) * (-1 if rng.random() < 0.2 else 1) for _ in range(3)])
    else:
        s = Vector((1, 1, 1))
    return Matrix.LocRotScale(rnd_vec(3), q, s)


def control_points(n, straight, tilted, radii):
    """n points: on a line (straight) or random with sharp turns."""
    if straight:
        a, d = rnd_vec(), rnd_vec(1).normalized()
        ts = [i * 1.2 + rng.uniform(-0.3, 0.3) for i in range(n)]
        pts = [a + d * t for t in ts]
    else:
        pts = [rnd_vec() for _ in range(n)]
    tilt = [rng.uniform(-3, 3) if tilted else 0.0 for _ in range(n)]
    rad = [rng.uniform(0.2, 2.0) if radii else 1.0 for _ in range(n)]
    return pts, tilt, rad


def make_spline(cu, kind, n, cyclic, straight, tilted, radii, res=None):
    sp = cu.splines.new(kind)
    pts, tilt, rad = control_points(n, straight, tilted, radii)
    if kind == "BEZIER":
        sp.bezier_points.add(n - 1)
        for i, (bp, p) in enumerate(zip(sp.bezier_points, pts)):
            if straight:
                d = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
                bp.handle_left_type = bp.handle_right_type = "FREE"
                bp.co = p
                # Short of the neighbours (0.6 apart at least): a handle past one turns the line back on itself.
                bp.handle_left = p - d * rng.uniform(0.05, 0.25)
                bp.handle_right = p + d * rng.uniform(0.05, 0.25)
            else:
                ht = rng.choice(["FREE", "FREE", "AUTO", "VECTOR", "ALIGNED"])
                bp.handle_left_type = bp.handle_right_type = ht
                bp.co = p
                if ht in ("FREE", "ALIGNED"):
                    bp.handle_left = p + rnd_vec(1)
                    bp.handle_right = p + rnd_vec(1)
            bp.tilt, bp.radius = tilt[i], rad[i]
    else:
        sp.points.add(n - 1)
        for i, (bp, p) in enumerate(zip(sp.points, pts)):
            w = rng.uniform(0.3, 2.5) if kind == "NURBS" else 1.0
            bp.co = (*p, w)
            bp.tilt, bp.radius = tilt[i], rad[i]
    sp.use_cyclic_u = cyclic
    sp.resolution_u = res if res is not None else rng.choice([1, 2, 3, 4, 6, 12])
    if kind == "NURBS":
        sp.order_u = rng.randint(2, min(6, n))
        knots = rng.choice(["uniform", "endpoint", "bezier", "both"])
        sp.use_endpoint_u = knots in ("endpoint", "both")
        sp.use_bezier_u = knots in ("bezier", "both")
    sp.tilt_interpolation = rng.choice(INTERP)
    sp.radius_interpolation = rng.choice(INTERP)
    return sp


def spline_data(sp):
    d = dict(type=sp.type, use_cyclic_u=sp.use_cyclic_u, resolution_u=sp.resolution_u, order_u=sp.order_u,
             use_endpoint_u=sp.use_endpoint_u, use_bezier_u=sp.use_bezier_u,
             tilt_interpolation=sp.tilt_interpolation, radius_interpolation=sp.radius_interpolation)
    if sp.type == "BEZIER":
        d["points"] = [dict(co=vec(b.co), handle_left=vec(b.handle_left), handle_right=vec(b.handle_right),
                            handle_left_type=b.handle_left_type, handle_right_type=b.handle_right_type,
                            tilt=b.tilt, radius=b.radius) for b in sp.bezier_points]
    else:
        d["points"] = [dict(co=vec(b.co), tilt=b.tilt, radius=b.radius) for b in sp.points]
    return d


def random_curve_flags(cu):
    cu.use_path = rng.random() < 0.7
    cu.use_path_follow = rng.random() < 0.3
    cu.use_stretch = rng.random() < 0.3
    cu.use_deform_bounds = rng.random() < 0.3
    cu.use_radius = rng.random() < 0.7
    if rng.random() < 0.2:
        cu.bevel_depth = 0.05


def tess_of(ob):
    """The tessellated points: the curve's evaluated mesh without bevel."""
    bev = ob.data.bevel_depth
    ob.data.bevel_depth = 0.0
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [vec(v.co) for v in me.vertices]
    ev.to_mesh_clear()
    ob.data.bevel_depth = bev
    return pts


class Rig:
    def __init__(self, cu, obj_world=None):
        self.cu = cu
        self.ob = bpy.data.objects.new("path", cu)
        sc.collection.objects.link(self.ob)
        if obj_world is not None:
            self.ob.matrix_world = obj_world
        self.e = bpy.data.objects.new("rider", None)
        sc.collection.objects.link(self.e)
        self.con = self.e.constraints.new("FOLLOW_PATH")
        self.con.target = self.ob
        self.evals = []

    def eval(self, owner=None, frame=None, **settings):
        self.e.matrix_world = owner if owner is not None else Matrix.Identity(4)
        if frame is not None:
            sc.frame_set(frame)
        for k, v in settings.items():
            if k.startswith("cu_"):
                setattr(self.cu, k[3:], v)
            else:
                setattr(self.con, k, v)
        bpy.context.view_layer.update()
        owner_in = self.e.matrix_basis.copy()
        c = self.con
        self.evals.append(dict(
            settings={k: (getattr(c, k) if not isinstance(getattr(c, k), float) else float("%.9g" % getattr(c, k)))
                      for k in CON_KEYS},
            eval_time=float("%.9g" % self.cu.eval_time), owner=rows(owner_in), expected=rows(self.e.matrix_world)))

    def case(self, name):
        cu = self.cu
        d = dict(name=name, curve={k: getattr(cu, k) for k in CURVE_KEYS}, splines=[spline_data(s) for s in cu.splines],
                 curve_world=rows(self.ob.matrix_world), tess=tess_of(self.ob), evals=self.evals)
        for k in ("twist_smooth", "path_duration", "eval_time"):
            d["curve"][k] = float("%.9g" % d["curve"][k])
        d["curve"].pop("eval_time")
        return d


def arc_factors(tess, cyclic, first):
    """Factors of the tessellated points along the path (the path starts at tessellated point `first`)."""
    pts = [Vector(p) for p in tess[first:] + tess[:first]]
    if cyclic:
        pts.append(pts[0])
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    return [c / cum[-1] for c in cum]


def path_cases(kind, count):
    cases = []
    for i in range(count):
        clear_scene()
        cu = bpy.data.curves.new("path", "CURVE")
        cu.dimensions = "3D"
        cyclic = i % 2 == 1
        straight = i % 4 == 0  # open: a straight cyclic spline turns back on itself
        n = rng.randint(2 if not cyclic else 3, 7) if kind != "NURBS" else rng.randint(3, 8)
        sp = make_spline(cu, kind, n, cyclic, straight, tilted=rng.random() < 0.7, radii=rng.random() < 0.7)
        random_curve_flags(cu)
        r = Rig(cu)
        bpy.context.view_layer.update()
        tess = tess_of(r.ob)
        first = (n - 1) * sp.resolution_u if kind == "BEZIER" and cyclic else 0
        on = arc_factors(tess, cyclic, first)
        fs = [0.0, 1.0] + rng.sample(on[1:-1], min(3, len(on) - 2))
        fs += [rng.uniform(0, 1) for _ in range(4)]
        fs += [(a + b) / 2 for a, b in rng.sample(list(zip(on, on[1:])), min(2, len(on) - 1))]
        for f in fs:
            cu.path_duration = rng.randint(1, 200)
            r.eval(use_fixed_location=True, offset_factor=f, use_curve_follow=True, use_curve_radius=True,
                   forward_axis="FORWARD_Y", up_axis="UP_Z", offset=rng.uniform(-50, 50))
        # The time mode, below 0 and above 1 (extrapolated when open, wrapped when cyclic), and at random.
        cu.path_duration = 100
        for f in [-0.37, 1.29, rng.uniform(-2, 3), rng.uniform(0, 1)]:
            off = rng.uniform(-30, 30)
            r.eval(use_fixed_location=False, cu_eval_time=f * 100 + off, offset=off, use_curve_follow=True,
                   use_curve_radius=True, forward_axis="FORWARD_Y", up_axis="UP_Z")
        cases.append(r.case(f"{kind.lower()}_{i}"))
    return cases


def constraint_cases(count):
    cases = []
    for i in range(count):
        clear_scene()
        cu = bpy.data.curves.new("path", "CURVE")
        cu.dimensions = "3D"
        kind = rng.choice(["POLY", "BEZIER", "NURBS"])
        cyclic = rng.random() < 0.4
        make_spline(cu, kind, rng.randint(3, 6), cyclic, straight=False, tilted=rng.random() < 0.7,
                    radii=rng.random() < 0.7)
        cu.use_path_clamp = rng.random() < 0.4
        cu.path_duration = rng.randint(1, 200)
        random_curve_flags(cu)
        keyed = i % 4 == 3
        if keyed:
            for fr in (1, 40):
                cu.eval_time = rng.uniform(-80, 280)
                cu.keyframe_insert("eval_time", frame=fr)
        r = Rig(cu, rand_matrix())
        for _ in range(8):
            fw, up = rng.choice(FORWARD), rng.choice(UP)
            if fw[-1] == up[-1] and rng.random() < 0.7:  # the same axis: the constraint does nothing
                up = rng.choice([u for u in UP if u[-1] != fw[-1]])
            settings = dict(forward_axis=fw, up_axis=up, use_curve_follow=rng.random() < 0.6,
                            use_curve_radius=rng.random() < 0.5, offset=rng.uniform(-60, 60),
                            offset_factor=rng.uniform(0, 1), use_fixed_location=rng.random() < 0.5)
            if keyed:
                settings["frame"] = rng.randint(-10, 50)
            else:
                settings["cu_eval_time"] = rng.uniform(-100, 300)
            r.eval(owner=rand_matrix(), **settings)
        cases.append(r.case(f"constraint_{i}"))
    return cases


def special_cases():
    cases = []

    def one(name, kind, pts, cyclic=False, twist="MINIMUM", second=None, order=None, res=3, tilt=None, smooth=0.0,
            endpoint=False, bezier=False):
        clear_scene()
        cu = bpy.data.curves.new("path", "CURVE")
        cu.dimensions = "3D"
        cu.twist_mode = twist
        cu.twist_smooth = smooth
        for spts in [pts] + ([second] if second else []):
            sp = cu.splines.new(kind)
            if kind == "BEZIER":
                sp.bezier_points.add(len(spts) - 1)
                for bp, p in zip(sp.bezier_points, spts):
                    bp.handle_left_type = bp.handle_right_type = "AUTO"
                    bp.co = p
            else:
                sp.points.add(len(spts) - 1)
                for bp, p in zip(sp.points, spts):
                    bp.co = (*p, 1.0)
            for j, t in enumerate(tilt or []):
                (sp.bezier_points if kind == "BEZIER" else sp.points)[j].tilt = t
            sp.use_cyclic_u = cyclic
            sp.resolution_u = res
            if order:
                sp.order_u = order
                sp.use_endpoint_u, sp.use_bezier_u = endpoint, bezier
        r = Rig(cu)
        for f in [0.0, 0.13, 0.5, 0.77, 1.0]:
            r.eval(use_fixed_location=True, offset_factor=f, use_curve_follow=True, use_curve_radius=True,
                   forward_axis=rng.choice(FORWARD[:2] + FORWARD[3:5]), up_axis="UP_Z")
        cases.append(r.case(name))

    one("vertical_start_up", "POLY", [(0, 0, 0), (0, 0, 1), (1, 0.3, 1.2)])
    one("vertical_start_down", "POLY", [(0.3, 0.2, 1), (0.3, 0.2, 0), (0, 1, 0)])
    one("vertical_z_up", "POLY", [(0.3, 0.2, 1), (0.3, 0.2, 0), (0, 1, 0)], twist="Z_UP")
    one("repeated_point", "POLY", [(0, 0, 0), (1, 0.2, 0), (1, 0.2, 0), (1, 1, 0.5)])
    one("two_splines", "POLY", [(0, 0, 0), (1, 0.2, 0), (1, 1, 0.5)], second=[(3, 3, 3), (4, 3, 2)])
    one("z_up_bezier", "BEZIER", [(0, 0, 0), (1, 0.2, 0.4), (1, 1, -0.5), (0, 2, 1)], twist="Z_UP",
        tilt=[0.3, -1, 2, 0.5])
    one("z_up_cyclic", "BEZIER", [(0, 0, 0), (1, 0.2, 0.4), (1, 1, -0.5), (0, 2, 1)], cyclic=True, twist="Z_UP")
    one("tilt_turns", "POLY", [(0, 0, 0), (1, 0.2, 0.1), (2, -0.3, 0.4), (3, 0.5, 0)], tilt=[0, 4.0, -3.5, 7.0])
    one("tilt_turns_cyclic", "POLY", [(0, 0, 0), (1, 0.2, 0.1), (2, -0.3, 0.4), (1, 1.5, 0)], cyclic=True,
        tilt=[0, 4.0, -3.5, 7.0])
    one("nurbs_order_6", "NURBS", [(0, 0, 0), (1, 0.2, 0.4), (1, 1, -0.5), (0, 2, 1), (-1, 1, 0), (-1, 0, 1),
                                   (0, -1, 0.2)], order=6, res=5)
    one("nurbs_order_6_cyclic", "NURBS", [(0, 0, 0), (1, 0.2, 0.4), (1, 1, -0.5), (0, 2, 1), (-1, 1, 0),
                                          (-1, 0, 1), (0, -1, 0.2)], order=6, res=5, cyclic=True)
    one("bezier_auto_cyclic", "BEZIER", [(0, 0, 0), (2, 0.2, 0.4), (1, 1, -0.5)], cyclic=True, res=7)
    ring = [(0, 0, 0), (1, 0.2, 0.4), (1, 1, -0.5), (0, 2, 1), (-1, 1, 0), (-1, 0, 1), (0, -1, 0.2), (0.5, -1, -0.5)]
    one("nurbs_bezier_cyclic_3", "NURBS", ring[:6], order=3, res=4, cyclic=True, bezier=True)
    one("nurbs_bezier_cyclic_5", "NURBS", ring, order=5, res=3, cyclic=True, bezier=True)
    one("nurbs_both_cyclic_4", "NURBS", ring[:6], order=4, res=4, cyclic=True, bezier=True, endpoint=True)
    one("nurbs_both_open_3", "NURBS", ring[:5], order=3, res=4, bezier=True, endpoint=True)
    one("nurbs_both_open_4", "NURBS", ring[:6], order=4, res=4, bezier=True, endpoint=True)
    one("nurbs_endpoint_cyclic_4", "NURBS", ring[:5], order=4, res=4, cyclic=True, endpoint=True)
    one("nurbs_no_path", "NURBS", ring[:5], order=4, res=4, cyclic=True, bezier=True)
    one("bezier_res_1", "BEZIER", [(0, 0, 0), (2, 0.2, 0.4), (1, 1, -0.5), (3, 1, 0)], res=1)
    return cases


def write(name, cases):
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump({"cases": cases}, f, separators=(",", ":"))
    print(name, len(cases), os.path.getsize(path))


write("poly", path_cases("POLY", 24))
write("bezier", path_cases("BEZIER", 30))
write("nurbs", path_cases("NURBS", 30))
write("constraint", constraint_cases(40))
write("special", special_cases())
