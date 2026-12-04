"""Target references used across the build spec:
  [x, y, z]                       a world point
  {prop = "car", point = [..]}    a point in a prop's local frame (follows the prop)
  {cast = "rin", point = [..]}    a point in a cast member's frame: its model root, at `[[cast]] at`, turned by `yaw` (x its
                                  left, y behind it, z up: the model faces -Y), so a pose, a gaze or a camera written with
                                  it keeps working when the member is moved to another place in the world. Read where the
                                  root stands when the stage asks (a `sit` pose moves its member's root before it reads
                                  its own targets)
  {path = "road:road", s = 640, offset = -6.0 | "fwd1", z = 1.2}   a point beside a set's path: arc length s (m),
                                  offset (m left of the centreline, or a lane name), height above the road
  "car:road"                      a prop use point by name (look / rest / grip / sit / feet / anchor / surface / pose)
  "cast:rin" | "cast:rin.head"    another character's eyes (default) or one of their bones (semantic name)
  "camera"                        the active camera"""
import numpy as np

from ...scn.xf import Vector

from .. import scene as S
from . import BuildError

CAMERA = set()                  # the active camera read as a target (a light aimed at it) since the build began: a
#                                 camera made again on the built scene (build.recamera) would leave what aimed at it


def path_point(ctx, ref):
    """{path = "set:path", s, offset (m or lane name), z}: a point beside a set's path, in world space."""
    set_name, _, path_name = ref["path"].partition(":")
    st = getattr(ctx, "sets", {}).get(set_name)
    if st is None or path_name not in st.card.get("paths", {}):
        raise BuildError(f"target {ref!r}: no path {path_name!r} on set {set_name!r}")
    off = ref.get("offset", 0.0)
    if isinstance(off, str):
        lanes = {ln["name"]: float(ln["offset"]) for ln in st.card["paths"][path_name].get("lanes", [])}
        if off not in lanes:
            raise BuildError(f"target {ref!r}: lane {off!r} not in {sorted(lanes)}")
        off = lanes[off]
    path = st.path(path_name)
    s = float(ref.get("s", 0.0))
    if not 0.0 <= s <= path.length:
        raise BuildError(f"target {ref!r}: s outside the path (0..{path.length:.0f} m)")
    return Vector(tuple(path.offset(np.array([s]), float(off), float(ref.get("z", 0.0)))[0]))


def eyes(member):
    arm = member.arm
    smap = S.semantic_map(arm)
    pts = [arm.matrix_world @ arm.pose.bones[smap[k]].head for k in ("eye.L", "eye.R") if k in smap]
    if not pts:
        pts = [arm.matrix_world @ arm.pose.bones[smap["head"]].tail]
    return sum(pts, Vector()) / len(pts)


def objects(ctx, ref):
    """The objects `point(ctx, ref)` reads (for mkmmd.blender.scope.only): a prop's root and the object a use point rides,
    a member's root and armature, a set's root, the active camera; none for a world point."""
    if isinstance(ref, dict):
        if "prop" in ref and ref["prop"] in ctx.props:
            return [ctx.props[ref["prop"]].root]
        if "cast" in ref and ref["cast"] in ctx.cast:
            m = ctx.cast[ref["cast"]]
            return [m.root, m.arm]
        if "path" in ref:
            st = getattr(ctx, "sets", {}).get(ref["path"].partition(":")[0])
            return [st.root] if st is not None else []
        return []
    if not isinstance(ref, str):
        return []
    if ref == "camera":
        CAMERA.add(ref)
        return [ctx.sc.scene.camera] if ctx.sc.scene.camera is not None else []
    if ref.startswith("cast:"):
        m = ctx.cast.get(ref[5:].partition(".")[0])
        return [m.root, m.arm] if m is not None else []
    prop, _, use = ref.partition(":")
    if prop not in ctx.props:
        return []
    out = [ctx.props[prop].root]
    for items in ctx.props[prop].card.get("use", {}).values():
        for u in items if isinstance(items, list) else []:
            if isinstance(u, dict) and u.get("name") == use and u.get("object") and u["object"] in ctx.sc.objects:
                out.append(ctx.sc.objects[u["object"]])
    return out


def point(ctx, ref, frame=None):
    """World position of a reference at the current scene frame (callers frame_set first when it moves)."""
    if isinstance(ref, (list, tuple)) and len(ref) == 3:
        return Vector(ref)
    if isinstance(ref, dict) and "prop" in ref:
        return ctx.props[ref["prop"]].world(ref.get("point", (0, 0, 0)))
    if isinstance(ref, dict) and "cast" in ref:
        m = ctx.cast.get(ref["cast"])
        if m is None:
            raise BuildError(f"target {ref!r}: no cast member {ref['cast']!r}")
        p = ctx.sc.world(m.root) @ Vector(ref.get("point", (0, 0, 0)))
        if not ref.get("bone"):
            return p
        try:
            pb = m.arm.pose.bones[S.resolve_bone(m.arm, ref["bone"])]
        except KeyError as e:
            raise BuildError(f"target {ref!r}: {e.args[0]}") from None
        A = ctx.sc.world(m.arm)                          # where the point is at rest, carried by the bone's move since
        return A @ (pb.matrix @ pb.bone.matrix_local.inverted() @ (A.inverted() @ p))   # its rest pose
    if isinstance(ref, dict) and "path" in ref:
        return path_point(ctx, ref)
    if isinstance(ref, str):
        if ref == "camera":
            CAMERA.add(ref)
            cam = ctx.sc.scene.camera
            if cam is None:
                raise BuildError("target \"camera\": there is no camera yet (the shots stage makes them), so `camera` is only valid "
                                 "in a [[light]] `look` (the lights stage runs after shots) or in a stage after shots, and "
                                 "the project needs a [[shot]]")
            return ctx.sc.world(cam).translation.copy()
        if ref.startswith("cast:"):
            name, _, bone = ref[5:].partition(".")
            m = ctx.cast.get(name)
            if m is None:
                raise BuildError(f"{ref}: no cast member {name!r}")
            if not bone:
                return eyes(m)
            b = S.resolve_bone(m.arm, bone)
            return ctx.sc.world(m.arm) @ m.arm.pose.bones[b].head
        prop, _, use = ref.partition(":")
        if prop in ctx.props:
            p = ctx.props[prop]
            for kind in ("look", "rest", "grip", "sit", "anchor", "surface", "pose"):
                for u in p.card.get("use", {}).get(kind, []):
                    if u["name"] == use:
                        if u.get("object") and u["object"] in ctx.sc.objects:     # use points that ride an
                            return ctx.sc.world(ctx.sc.objects[u["object"]]).translation.copy()   # object
                        if "point" in u:
                            return p.world(u["point"])
                        if "center" in u:
                            return p.world(u["center"])
                        if "hip" in u:
                            return p.world(u["hip"])
                        if "a" in u:
                            return (p.world(u["a"]) + p.world(u["b"])) / 2
            raise BuildError(f"{ref}: prop {prop!r} has no use point {use!r}")
    raise BuildError(f"cannot resolve target {ref!r}")


# ---------------------------------------------------------------------------------------- sampled (one walk, all frames)
def _use(ctx, prop, use):
    """The use point `prop:use` of a prop card as `point` finds it: (the object it rides or None, the entry)."""
    p = ctx.props[prop]
    for kind in ("look", "rest", "grip", "sit", "anchor", "surface", "pose"):
        for u in p.card.get("use", {}).get(kind, []):
            if u["name"] == use:
                if u.get("object") and u["object"] in ctx.sc.objects:
                    return ctx.sc.objects[u["object"]], u
                if any(k in u for k in ("point", "center", "hip", "a")):
                    return None, u
    raise BuildError(f"{prop}:{use}: prop {prop!r} has no use point {use!r}")


def _eyes_bones(member):
    smap = S.semantic_map(member.arm)
    eyes_b = [smap[k] for k in ("eye.L", "eye.R") if k in smap]
    return (eyes_b, "head") if eyes_b else ([smap["head"]], "tail")


def ask(ctx, ref, req):
    """Add to the Request `req` (mkmmd.scn) what `points(ctx, ref, got)` reads; raises BuildError as `point` does for
    a reference it cannot resolve."""
    if isinstance(ref, (list, tuple)) and len(ref) == 3:
        return req
    if isinstance(ref, dict) and "prop" in ref:
        return req.world(ctx.props[ref["prop"]].root)
    if isinstance(ref, dict) and "cast" in ref:
        m = ctx.cast.get(ref["cast"])
        if m is None:
            raise BuildError(f"target {ref!r}: no cast member {ref['cast']!r}")
        req.world(m.root)
        if ref.get("bone"):
            try:
                b = S.resolve_bone(m.arm, ref["bone"])
            except KeyError as e:
                raise BuildError(f"target {ref!r}: {e.args[0]}") from None
            req.world(m.arm).bones(m.arm, [b], matrix=True)
        return req
    if isinstance(ref, dict) and "path" in ref:
        path_point(ctx, ref)
        return req
    if isinstance(ref, str):
        if ref == "camera":
            CAMERA.add(ref)
            cam = ctx.sc.scene.camera
            if cam is None:
                point(ctx, ref)                          # its error
            return req.world(cam)
        if ref.startswith("cast:"):
            name, _, bone = ref[5:].partition(".")
            m = ctx.cast.get(name)
            if m is None:
                raise BuildError(f"{ref}: no cast member {name!r}")
            if not bone:
                bones, end = _eyes_bones(m)
                return req.world(m.arm).bones(m.arm, bones, **{end: True})
            return req.world(m.arm).bones(m.arm, [S.resolve_bone(m.arm, bone)], head=True)
        prop, _, use = ref.partition(":")
        if prop in ctx.props:
            ob, _ = _use(ctx, prop, use)
            return req.world(ob if ob is not None else ctx.props[prop].root)
    raise BuildError(f"cannot resolve target {ref!r}")


def _f32(v):
    return np.asarray(v, np.float32)


def points(ctx, ref, got):
    """`point(ctx, ref)` on every frame of the Sample `got` (what `ask` added to its request): [F, 3] float64 world
    points, computed as `point` computes them on each frame (mathutils' float32 arithmetic through mkmmd.scn.xf's
    array forms: the same numbers to the bit)."""
    from ...scn import xf
    F = len(got.frames)
    if isinstance(ref, (list, tuple)) and len(ref) == 3:
        return np.repeat(_f32(ref)[None].astype(float), F, 0)
    if isinstance(ref, dict) and "prop" in ref:
        W = got.matrix_world(ctx.props[ref["prop"]].root)
        return xf.matvec(W, _f32(ref.get("point", (0, 0, 0)))).astype(float)
    if isinstance(ref, dict) and "cast" in ref:
        m = ctx.cast[ref["cast"]]
        R = got.matrix_world(m.root)
        if not ref.get("bone"):
            return xf.matvec(R, _f32(ref.get("point", (0, 0, 0)))).astype(float)
        b = S.resolve_bone(m.arm, ref["bone"])
        bs = got.bones(m.arm)
        Pm = bs.matrix[:, bs.index(b)]
        Li = m.arm.data.bones[b].matrix_local.inverted()
        A = got.matrix_world(m.arm)
        out = np.empty((F, 3))
        for i in range(F):                               # a 4x4 inverse a frame: kept in xf's (mathutils') arithmetic
            Ai, p = xf.Matrix(A[i].tolist()), xf.Matrix(R[i].tolist()) @ xf.Vector(ref.get("point", (0, 0, 0)))
            out[i] = tuple(Ai @ (xf.Matrix(Pm[i].tolist()) @ Li @ (Ai.inverted() @ p)))
        return out
    if isinstance(ref, dict) and "path" in ref:
        return np.repeat(_f32(tuple(path_point(ctx, ref)))[None].astype(float), F, 0)
    if isinstance(ref, str):
        if ref == "camera":
            return got.matrix_world(ctx.sc.scene.camera)[:, :3, 3].astype(float)
        if ref.startswith("cast:"):
            name, _, bone = ref[5:].partition(".")
            m = ctx.cast[name]
            A = got.matrix_world(m.arm)
            bs = got.bones(m.arm)
            if bone:
                return xf.matvec(A, bs.head[:, bs.index(S.resolve_bone(m.arm, bone))]).astype(float)
            names, end = _eyes_bones(m)
            pts = [xf.matvec(A, getattr(bs, end)[:, bs.index(n)]) for n in names]
            s = pts[0]                                   # sum(pts, Vector()) / len(pts), in float32
            for p in pts[1:]:
                s = s + p
            return (s * np.float32(1.0 / len(pts))).astype(float)
        prop, _, use = ref.partition(":")
        p = ctx.props[prop]
        ob, u = _use(ctx, prop, use)
        if ob is not None:
            return got.matrix_world(ob)[:, :3, 3].astype(float)
        W = got.matrix_world(p.root)
        for k in ("point", "center", "hip"):
            if k in u:
                return xf.matvec(W, _f32(u[k])).astype(float)
        return ((xf.matvec(W, _f32(u["a"])) + xf.matvec(W, _f32(u["b"]))) * np.float32(0.5)).astype(float)
    raise BuildError(f"cannot resolve target {ref!r}")
