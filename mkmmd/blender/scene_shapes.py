"""Shapes read off the scene through the scene interface (mkmmd.scn): collider specs resolved to the solvers' items
(docs/design.md: Colliders; the sim stage, `mk check`'s sample op) and the evaluated geometry a render shows of objects
and props (the props stage's form guard, mkmmd.blender.build.form_warn; the sample op's `meshes`). `sc` is the scene
(`mkmmd.scn.current()` when not given)."""
import json
from contextlib import contextmanager
from fnmatch import fnmatchcase

import numpy as np

from .. import scn
from ..core import bonemap
from ..scn import xf
from . import scene as S


def _mat(m):
    return np.array([list(r) for r in m], float)

def mm(A, B):
    """`A @ B` in float64 (broadcast; `B` a matrix or a vector) with each output its products summed one after
    another in index order and no fused multiply-add: the bits of numpy's own matmul loop, which Blender's numpy
    (built without BLAS) runs, on any numpy (a BLAS sums and fuses as it likes: last bits apart, cache keys missed)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    s = A[..., :, 0:1] * B[..., 0:1, :]
    for k in range(1, A.shape[-1]):
        s = s + A[..., :, k:k + 1] * B[..., k:k + 1, :]
    return s[..., 0] if vec else s


def inv(M):
    """Inverses of (..., n, n) float64 matrices with the bits of `np.linalg.inv` in Blender's numpy (reference
    LAPACK's dgesv(A, I) as numpy's own lapack_lite runs it), on any numpy: LU with partial pivoting (the first
    largest), the column below a pivot scaled by its reciprocal, rank-one updates skipping zero entries, the row
    interchanges on the identity, then the unit-lower and the upper triangular solves, each operation in that order."""
    A = np.array(M, float, copy=True)
    shp, n = A.shape[:-2], A.shape[-1]
    A = A.reshape(-1, n, n)
    N = len(A)
    rows = np.arange(N)
    piv = np.zeros((N, n), np.int64)
    for j in range(n):
        jp = j + np.argmax(np.abs(A[:, j:, j]), axis=1)            # the first of the largest
        piv[:, j] = jp
        nz = A[rows, jp, j] != 0.0
        sw = nz & (jp != j)
        tmp = A[rows[sw], j].copy()
        A[rows[sw], j] = A[rows[sw], jp[sw]]
        A[rows[sw], jp[sw]] = tmp
        if j < n - 1:
            d = A[:, j, j]
            big = nz & (np.abs(d) >= 2.2250738585072014e-308)
            small = nz & ~big
            with np.errstate(divide="ignore", invalid="ignore"):
                r = 1.0 / d
                A[big, j + 1:, j] = r[big, None] * A[big, j + 1:, j]
                A[small, j + 1:, j] = A[small, j + 1:, j] / d[small, None]
            for c in range(j + 1, n):
                t = -1.0 * A[:, j, c]
                upd = A[:, j + 1:, c] + A[:, j + 1:, j] * t[:, None]
                A[:, j + 1:, c] = np.where((A[:, j, c] != 0.0)[:, None], upd, A[:, j + 1:, c])
    B = np.broadcast_to(np.eye(n), (N, n, n)).copy()
    for k in range(n):
        p = piv[:, k]
        sw = p != k
        tmp = B[rows[sw], k].copy()
        B[rows[sw], k] = B[rows[sw], p[sw]]
        B[rows[sw], p[sw]] = tmp
    for k in range(n):
        go = B[:, k, :] != 0.0
        bk = B[:, k, :]
        for i in range(k + 1, n):
            B[:, i, :] = np.where(go, B[:, i, :] - bk * A[:, i, k][:, None], B[:, i, :])
    for k in range(n - 1, -1, -1):
        go = B[:, k, :] != 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            B[:, k, :] = np.where(go, B[:, k, :] / A[:, k, k][:, None], B[:, k, :])
        bk = B[:, k, :]
        for i in range(k):
            B[:, i, :] = np.where(go, B[:, i, :] - bk * A[:, i, k][:, None], B[:, i, :])
    return B.reshape(*shp, n, n)



def _arm(name):
    return S.find_armature(name or None)


# ---------------------------------------------------------------- colliders
def resolve_collider(spec, default_arm, sc=None):
    """One collider spec -> list of items {kind, source, tag, geometry...} (geometry in the source frame). A spec's
    `families` (the chain families it acts on; default all) goes with each of its items. An object's scale and bounds
    are read where the scene stands."""
    items = _collider_items(spec, default_arm, sc or scn.current())
    return [dict(it, families=list(spec["families"])) for it in items] if spec.get("families") else items


def _collider_items(spec, default_arm, sc):
    t = spec["type"]
    tag = spec.get("tag") or spec.get("object") or spec.get("bone") or t
    rnd = float(spec.get("rnd", 0.0))
    if t == "floor":
        return [{"kind": "floor", "source": ["world", "", ""], "tag": "floor", "z": float(spec.get("z", 0.0))}]
    if t == "prop":                                      # every collider of a prop's card (stored on its root at save)
        root = sc.objects.get(spec.get("prop", ""))
        if root is None or "mk_colliders" not in root.keys():
            raise ValueError(f"collider spec {spec!r}: no prop {spec.get('prop')!r} with stored colliders (rebuild)")
        arm = spec.get("armature") or default_arm
        return [it for s in json.loads(root["mk_colliders"]) for it in resolve_collider(s, arm, sc)]
    if "object" in spec:
        ob = sc.objects[spec["object"]]
        src = ["object", "", ob.name]
        scale = np.array(sc.world(ob).to_scale())
        bb = sc.bounds(ob).astype(float) * scale
        lo, hi = bb.min(0), bb.max(0)
        ctr, half = (lo + hi) / 2, (hi - lo) / 2
        if t == "box":
            M = np.eye(4)
            M[:3, 3] = ctr
            return [{"kind": "box", "source": src, "tag": tag, "M": M.tolist(), "half": half.tolist(), "rnd": rnd}]
        if t == "cylinder":
            M = np.eye(4)
            M[:3, 3] = spec.get("center", [0.0, 0.0, 0.0])
            R = float(spec.get("R", max(half[0], half[1])))
            hh = float(spec.get("half_h", half[2]))
            return [{"kind": "cylinder", "source": src, "tag": tag, "M": M.tolist(), "R": R, "hh": hh, "rnd": rnd}]
        if t == "capsule":
            return [{"kind": "capsule", "source": src, "tag": tag, "a": spec["a"], "b": spec["b"],
                     "R": float(spec["R"])}]
        if t == "sphere":
            return [{"kind": "sphere", "source": src, "tag": tag, "c": spec.get("c", ctr.tolist()),
                     "R": float(spec.get("R", half.max()))}]
        if t == "ring":                                  # a torus about the object's local Z: capsules round it
            n = int(spec.get("segments", 16))
            k = float(scale[0])
            R, tube = float(spec["radius"]) * k, float(spec["tube"]) * k
            a = 2 * np.pi * np.arange(n) / n
            pts = np.stack([R * np.cos(a), R * np.sin(a), np.zeros(n)], 1).tolist()
            return [{"kind": "capsule", "source": src, "tag": tag, "a": pts[i], "b": pts[(i + 1) % n], "R": tube}
                    for i in range(n)]
        raise ValueError(f"collider type {t!r} on an object: box cylinder capsule sphere ring")
    if t == "cylinder" and "center" in spec:
        M = np.eye(4)
        M[:3, 3] = spec["center"]
        return [{"kind": "cylinder", "source": ["world", "", ""], "tag": tag, "M": M.tolist(), "R": float(spec["R"]),
                 "hh": float(spec["half_h"]), "rnd": rnd}]
    if t in ("capsule", "fingers"):
        arm = _arm(spec.get("armature") or default_arm)
        mw = sc.world(arm)
        if t == "capsule" and "a" in spec:               # a segment of the model's rest space riding on a bone
            b0 = S.resolve_bone(arm, spec["bone"])
            inv = (mw @ arm.data.bones[b0].matrix_local).inverted()
            a, b = (list(inv @ (mw @ xf.Vector(spec[k]))) for k in ("a", "b"))
            return [{"kind": "capsule", "source": ["bone", arm.name, b0], "tag": tag, "a": a, "b": b,
                     "R": float(spec["R"])}]
        pairs = []
        if t == "capsule":
            pairs.append((S.resolve_bone(arm, spec["bone"]), S.resolve_bone(arm, spec["to"]), float(spec["R"])))
        else:                                            # every finger segment, and the palm: wrist -> finger bases
            radius = {"thumb": 0.010, "index": 0.009, "middle": 0.009, "ring": 0.0085, "little": 0.008, "palm": 0.016}
            radius.update(spec.get("radius", {}))
            smap = S.semantic_map(arm)
            for side in spec.get("sides", ["L", "R"]):
                for fing, sems in bonemap.FINGERS.items():
                    names = [smap[f"{s}.{side}"] for s in sems if f"{s}.{side}" in smap]
                    pairs += [(a, b, radius[fing]) for a, b in zip(names[:-1], names[1:])]
                wrist = smap.get(f"wrist.{side}")
                for base in ("index1", "middle1", "little1"):
                    if wrist and f"{base}.{side}" in smap:
                        pairs.append((wrist, smap[f"{base}.{side}"], radius["palm"]))
        out = []
        for b0, b1, R in pairs:
            rest = mw @ arm.data.bones[b0].matrix_local
            e = rest.inverted() @ (mw @ arm.data.bones[b1].head_local)
            out.append({"kind": "capsule", "source": ["bone", arm.name, b0], "tag": spec.get("tag", "hand"),
                        "a": [0.0, 0.0, 0.0], "b": list(e), "R": R})
        return out
    raise ValueError(f"collider spec {spec!r}: give an object, a world center, bone+to, bone+a+b, fingers or floor")


# ---------------------------------------------------------------- evaluated geometry
GEOMETRY = {"MESH", "CURVE", "SURFACE", "FONT", "META"}      # object types whose evaluated geometry converts to a mesh


def _character_root(o):
    """An MMD model's root empty (mmd_tools stores its `mmd_type` enum as a number, ROOT = 2): what hangs below it is a
    character, not part of a prop."""
    return o.type == "EMPTY" and o.get("mmd_type") == 2


def _rendered(o):
    """Does a render show this object: not a collider shape, not hidden from render (itself or all its collections), and
    visible to the camera."""
    return (not o.get("mk_collider") and not o.hide_render and o.visible_camera
            and not (o.users_collection and all(c.hide_render for c in o.users_collection)))


def _visible_geometry(root):
    """The geometry objects below `root` that a render shows (`_rendered`), characters excluded (their subtrees are
    skipped); in name order."""
    out = []
    for c in sorted(root.children, key=lambda o: o.name):
        if _character_root(c):
            continue
        if c.type in GEOMETRY and _rendered(c):
            out.append(c)
        out += _visible_geometry(c)
    return out


def _find_object(sc, name, what):
    ob = sc.objects.get(name)
    if ob is None:
        near = [o.name for o in sc.objects if name.lower() in o.name.lower()][:8]
        raise ValueError(f"mesh {what} {name!r}: no such object" + (f" (similar: {near})" if near else ""))
    return ob


def _mesh_objects(sc, spec):
    """The objects of one mesh request, in order and without repeats."""
    obs = []
    props = spec.get("prop") or []
    for prop in [props] if isinstance(props, str) else props:
        obs += _visible_geometry(_find_object(sc, prop, "prop"))
    for name in spec.get("objects") or []:
        ob = _find_object(sc, name, "object")
        if ob.type not in GEOMETRY:
            raise ValueError(f"mesh object {name!r} is a {ob.type}, not geometry (the root of a prop goes in `prop`)")
        obs.append(ob)
    skip = list(spec.get("exclude") or [])
    out = {}
    for ob in obs:
        if not any(fnmatchcase(ob.name, pat) for pat in skip):
            out.setdefault(ob.name, ob)
    return list(out.values())


@contextmanager
def _render_settings(obs):
    """Modifiers as a render evaluates them: only the ones shown in renders, Subdivision Surface and Multires at their
    render levels. The viewport settings come back afterwards (`mk serve` keeps the scene between jobs)."""
    saved = []
    try:
        for ob in obs:
            for md in ob.modifiers:
                saved.append((md, "show_viewport", md.show_viewport))
                if md.type in ("SUBSURF", "MULTIRES"):
                    saved.append((md, "levels", md.levels))
                    md.levels = md.render_levels
                md.show_viewport = md.show_render
        yield
    finally:
        for md, attr, value in reversed(saved):
            setattr(md, attr, value)


def _world_mesh(sc, ob):
    """World-space vertices (n,3) and triangle corners (m,3) of the evaluated object: modifiers, shape keys, armature
    poses and geometry nodes applied, as a render at this frame sees it."""
    me = sc.mesh(ob)
    M = me.matrix_world.astype(float)
    tri = me.triangles
    if np.linalg.det(M[:3, :3]) < 0:                      # mirrored by a negative scale: keep the normals outward
        tri = tri[:, ::-1]
    return mm(me.vertices.astype(float), M[:3, :3].T) + M[:3, 3], tri


def render_meshes(specs, out, sc=None):
    """Fill `out` with mesh_v_k / mesh_t_k / mesh_o_k for every request {objects, prop, exclude, frame} (world space,
    each at its own frame; frame None: where the scene stands); returns their reply entries (objects, frame, the objects
    tagged `mk_form_exempt`, and the world matrix of every prop root asked for; `error` instead when a name does not
    exist: that request fails, the others do not). The scene is put back on its frame afterwards."""
    sc = sc or scn.current()
    keep = sc.frame_current
    meta = []
    try:
        for k, spec in enumerate(specs):
            if spec.get("frame") is not None and int(spec["frame"]) != sc.frame_current:
                sc.goto(int(spec["frame"]))
            try:
                obs = _mesh_objects(sc, spec)
            except ValueError as e:
                obs, err = [], str(e)
            else:
                err = None
            verts, tris, owner, base = [], [], [], 0
            with _render_settings(obs):
                sc.update()
                for j, ob in enumerate(obs):
                    V, T = _world_mesh(sc, ob)
                    verts.append(V)
                    tris.append(T + base)
                    owner.append(np.full(len(T), j, np.int32))
                    base += len(V)
            out[f"mesh_v_{k}"] = np.concatenate(verts) if verts else np.zeros((0, 3))
            out[f"mesh_t_{k}"] = np.concatenate(tris).astype(np.int32) if tris else np.zeros((0, 3), np.int32)
            out[f"mesh_o_{k}"] = np.concatenate(owner) if owner else np.zeros(0, np.int32)
            props = spec.get("prop") or []
            roots = {p: _mat(sc.world(sc.objects[p])).tolist()
                     for p in ([props] if isinstance(props, str) else props) if err is None}
            meta.append({"objects": [o.name for o in obs], "frame": sc.frame_current, "roots": roots,
                         "exempt": [o.name for o in obs if o.get("mk_form_exempt")], **({"error": err} if err else {})})
    finally:
        if sc.frame_current != keep:
            sc.goto(keep)
    return meta
