"""yarn: a thread of yarn between two figures, tied in a bow at one end and wound on a ball at the other (docs/design.md:
Yarn; mkmmd.core.yarn has the maths). The stage runs after everything that moves a figure (stepped, the marionette's
threads), so it reads the tie and the ball's place where the figures are on each pose, and keys:

  <name>          an empty at the world's origin, the parent of the rest (Yarn collection)
  <name>_thread   the thread: a bevelled poly curve of mkmmd.core.yarn.POINTS points from the tie to the ball's side, in
                  world coordinates (its first point the knot, its last where it leaves the ball: a fuse reads them)
  <name>_ball     the ball: a sphere of radius 1 with strands wound on it, keyed where it is, turned as it pays out,
                  scaled to its radius
  <name>_bow      the bow and the ring it is tied with, keyed on the tie in the tie's frame

each on the poses of its `step` grid (CONSTANT from half a frame before each, as the theatre's), or on every frame
without one. Materials: `<name>_yarn` (the thread, the ball, the bow) and `<name>_wind` (the strands on the ball): give
them tones with `[[vector.materials]]` rules."""
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix

from ...core import palette as PAL
from ...core import paper_theatre as PT
from ...core import yarn as YN
from .. import keys as K
from .. import scene as S
from .. import scope as SCOPE
from ..library import mesh as LM
from ..library import shell as SH
from ..library.sets import nightkit as NK
from . import BuildError, collection, targets
from . import walkmemo as WM


def _hex(ctx, c, where):
    try:
        return NK.hexof(ctx.palette, c)
    except (KeyError, ValueError, AttributeError) as e:
        raise BuildError(f"{where}: colour {c!r}: {e} (palette slots: {', '.join(sorted(ctx.palette))})") from None


def _material(name, hexc):
    m = LM.material(name, hexc, rough=0.9)
    m.diffuse_color = (*PAL.linear(hexc), 1.0)
    return m


def _point(ctx, ref, where):
    try:
        return np.array(tuple(targets.point(ctx, ref)), float)
    except BuildError as e:
        raise BuildError(f"{where}: {e}") from None
    except (KeyError, AttributeError) as e:
        raise BuildError(f"{where}: cannot read {ref!r}: {e}") from None


def _frame(ctx, ref):
    """The unscaled world rotation (3x3) of what the target `ref` rides: a bone's, a member's root, a prop's root (or the
    object a use point rides), the world's for a world point."""
    def rot(M):
        return np.array(M.to_3x3().normalized())
    if isinstance(ref, str) and ref.startswith("cast:"):
        name, _, bone = ref[5:].partition(".")
        m = ctx.cast[name]
        if not bone:
            return rot(m.root.matrix_world)
        return rot(m.arm.matrix_world @ m.arm.pose.bones[S.resolve_bone(m.arm, bone)].matrix)
    if isinstance(ref, str):
        prop, _, use = ref.partition(":")
        p = ctx.props.get(prop)
        if p is None:
            return np.eye(3)
        for items in p.card.get("use", {}).values():
            for u in items if isinstance(items, list) else []:
                if isinstance(u, dict) and u.get("name") == use and u.get("object") in bpy.data.objects:
                    return rot(bpy.data.objects[u["object"]].matrix_world)
        return rot(p.root.matrix_world)
    if isinstance(ref, dict) and "prop" in ref and ref["prop"] in ctx.props:
        return rot(ctx.props[ref["prop"]].root.matrix_world)
    if isinstance(ref, dict) and "cast" in ref and ref["cast"] in ctx.cast:
        m = ctx.cast[ref["cast"]]
        if ref.get("bone"):
            return rot(m.arm.matrix_world @ m.arm.pose.bones[S.resolve_bone(m.arm, ref["bone"])].matrix)
        return rot(m.root.matrix_world)
    return np.eye(3)


def _curve(name, coll, parent, mat, radius):
    SH.purge(name)
    old = bpy.data.curves.get(name)
    if old is not None and old.users == 0:
        bpy.data.curves.remove(old)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 1
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(YN.POINTS - 1)
    for i, p in enumerate(sp.points):
        p.co = (0.0, 0.0, -i / (YN.POINTS - 1), 1.0)
    cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    coll.objects.link(o)
    o.parent = parent
    return o


def _quats(Rs):
    """(n, 4) quaternions (w, x, y, z) of rotations (n, 3, 3), each on the side of the one before (no flips)."""
    out = np.array([YN.quat(R) for R in Rs])
    for i in range(1, len(out)):
        if out[i] @ out[i - 1] < 0.0:
            out[i] = -out[i]
    return out


def _shown_keys(ctx, P, objs):
    """Hide the yarn's objects on every frame outside its `shows` windows (CONSTANT, keyed where it changes)."""
    if not P["shows"]:
        return
    frames = np.arange(ctx.start, ctx.end + 1)
    show = YN.shown(P, (frames - ctx.frame0) / ctx.fps)
    at = [0] + [i for i in range(1, len(frames)) if show[i] != show[i - 1]]
    for ob in objs:
        K.set_fcurve(ob, "hide_render", 0, frames[at].astype(float), (~show[at]).astype(float), interp="CONSTANT")


def build_one(ctx, P, coll):
    where = f"yarn {P['name']!r}"
    N = YN.names(P)
    mats = YN.materials(P)
    yarn = _material(mats["yarn"], _hex(ctx, P["color"], f"{where} color"))
    wind = _material(mats["wind"], _hex(ctx, P["wind"], f"{where} wind"))
    SH.purge(N["root"])
    root = bpy.data.objects.new(N["root"], None)
    root.empty_display_size = 0.05
    coll.objects.link(root)
    thread = _curve(N["thread"], coll, root, yarn, P["radius"])
    r0 = 0.5 * P["ball"]["size"]
    ball = SH.mesh_object(N["ball"], YN.ball_mesh(P["radius"] / r0, P["seed"]), coll, root,
                          lambda i: wind if i == 1 else yarn)
    ball.rotation_mode = "QUATERNION"
    objs = [thread, ball]
    bow = None
    if P["bow"] is not None:
        bow = SH.mesh_object(N["bow"], YN.bow_mesh(P["bow"], P["radius"]), coll, root, lambda i: yarn)
        bow.rotation_mode = "QUATERNION"
        objs.append(bow)
    for o in (ball, bow):
        if o is not None:
            SH.exempt(o, "yarn: soft thread wound and tied, no hard form")

    f_first = int(ctx.start + ctx.settle)                      # the pose settles over the pre-roll's first frames
    keys, ts, interp = PT.key_times(f_first, ctx.end, ctx.frame0, ctx.fps, P["step"], P["step_from"])
    shown_f = np.round(ctx.frame0 + ts * ctx.fps).astype(int)
    shown_f = np.clip(shown_f, f_first, ctx.end)
    n = len(ts)
    A = np.empty((n, 3))
    C = np.empty((n, 3))
    tied = np.empty((n, 3))
    tie = np.empty((n, 3, 3))
    turn = np.array(Euler(tuple(math.radians(a) for a in (P["bow"] or {}).get("turn", (0, 0, 0))), "XYZ").to_matrix())
    knot = np.asarray((P["bow"] or {}).get("at", (0.0, 0.0, 0.0)), float)   # the thread starts at the bow's knot
    rides = YN.ball_rides(P, ts)
    refs = [P["from"], *P["ball"]["at"], *[r for k in P["ball"]["keys"] for r in k["at"]]]
    watch = [o for r in refs for o in targets.objects(ctx, r)]
    sc = bpy.context.scene
    keep = sc.frame_current
    bpy.context.view_layer.update()
    memo = WM.of(ctx)
    key = memo.key("yarn", watch, (repr(P), [int(f) for f in shown_f])) if memo is not None else None
    got = memo.get(key) if memo is not None else None
    if got is not None:                               # what the walk read, kept (walkmemo)
        tied[:], tie[:], A[:], C[:] = got["tied"], got["tie"], got["A"], got["C"]
    else:
        with SCOPE.only(watch):
            for i, f in enumerate(shown_f):
                sc.frame_set(int(f))
                tied[i] = _point(ctx, P["from"], f"{where} from")
                R = _frame(ctx, P["from"]) @ turn
                tie[i] = R
                A[i] = tied[i] + R @ knot
                ats, off = rides[i]
                C[i] = np.mean([_point(ctx, r, f"{where} ball.at") for r in ats], axis=0) + np.asarray(off, float)
        if memo is not None:
            memo.put(key, {"tied": tied, "tie": tie, "A": A, "C": C})
    sc.frame_set(keep)
    res = YN.plan(P, ts, A, C, P["step"])

    cu = thread.data
    for q in range(YN.POINTS):
        for c in range(3):
            K.set_fcurve(cu, f"splines[0].points[{q}].co", c, keys, res["points"][:, q, c], interp=interp)
    if P["width"]:
        from ...core import perform as PF
        K.set_fcurve(cu, "bevel_depth", 0, keys, PF.eased_keys(ts, P["width"]), interp=interp)
    K.key_vec(ball, "location", keys, res["ball"], interp=interp)
    K.key_vec(ball, "rotation_quaternion", keys, _quats(res["rot"]), interp=interp)
    K.key_vec(ball, "scale", keys, np.repeat(res["radius"][:, None], 3, 1), interp=interp)
    if bow is not None:
        K.key_vec(bow, "location", keys, tied, interp=interp)
        K.key_vec(bow, "rotation_quaternion", keys, _quats(tie), interp=interp)
    _shown_keys(ctx, P, objs)
    on = YN.shown(P, ts)
    sel = on if on.any() else np.ones(n, bool)
    return {"objects": [o.name for o in [root, *objs]], "materials": mats, "poses": n,
            "frames": [int(shown_f[0]), int(shown_f[-1])], "step": P["step"],
            "span_m": [round(float(res["span"][sel].min()), 3), round(float(res["span"][sel].max()), 3)],
            "length_m": [round(float(res["length"][sel].min()), 3), round(float(res["length"][sel].max()), 3)],
            "sag_m": [round(float(res["sag"][sel].min()), 3), round(float(res["sag"][sel].max()), 3)],
            "paid_m": round(float(res["paid"][sel].max()), 3),
            "ball_mm": [round(2000.0 * float(res["radius"][sel].max()), 1),
                        round(2000.0 * float(res["radius"][sel].min()), 1)],
            "snaps": res["snaps"]}


def run(ctx):
    entries = ctx.data.get("yarn", [])
    if isinstance(entries, dict):
        entries = [entries]
    if not entries:
        return {}
    coll = collection("Yarn")
    out = {}
    seen = set()
    for i, spec in enumerate(entries):
        try:
            P = YN.normalize(spec, i)
        except YN.YarnError as e:
            raise BuildError(str(e)) from None
        if P["name"] in seen:
            raise BuildError(f"yarn {i}: name {P['name']!r} is given twice")
        seen.add(P["name"])
        try:
            out[P["name"]] = build_one(ctx, P, coll)
        except PT.TheatreError as e:
            raise BuildError(f"yarn {P['name']!r}: {e}") from None
        ctx.log("yarn", P["name"], out[P["name"]])
    return out
