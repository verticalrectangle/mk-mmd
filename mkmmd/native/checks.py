"""`mk check` and `mk q` on the scene a build left, Blender's or the native one (docs/native_build.md: "Checks and
questions on a built scene").

`scene_for(arg, project)` picks the scene: an explicit path (a .blend, or a scene file: a folder holding scene.json),
else the project's build by THE rule `mkmmd.native.build.last_build` (the native build's scene file when its record is
newer than the .blend). `run(op, args, scene, project)` answers an op of `mkmmd.blender.ops_core` / `ops_sample` /
`ops_hand` (`q`, `list`, `sample`, `visibility`, `hand_model`): on a .blend through Blender (`bridge.run`, as always),
on a scene file in this process on `mkmmd.native.scn_native` with no Blender (the same functions: they are written on
the scene interface).
`mk serve` has no native twin: a scene file is read in a fraction of a second."""
import json
import os
from pathlib import Path

import numpy as np

from .. import bridge
from . import rig

_OPEN = {}


def is_scene_file(path):
    """A native scene file: a folder with scene.json."""
    return path is not None and os.path.isfile(os.path.join(str(path), "scene.json"))


def scene_for(arg, project):
    """The scene `mk check` / `mk q` read: `arg` (a .blend or a scene file) when given, else the project's last build
    (`last_build`); a Path, or None when the project has no built scene."""
    if arg:
        return Path(arg).expanduser().resolve()
    if project is None or not project.blend:
        return None
    from .build import last_build
    got = last_build(str(Path(project.blend).expanduser().resolve()))
    return Path(got[1]) if got else Path(project.blend)


def open_scene(path):
    """The native scene of a scene file (kept for the process: one read for a check's sample and its rays), made the
    scene the helpers reach (`scn.use`). Its meshes are the build record's mesh dumps (`build.json`, mkmmd.native.build)
    and the hand-over's (`handover/meshes/`, mkmmd.native.scn_handover: the meshes the stages made or changed)."""
    from .. import scn
    from . import scn_native as SN
    key = str(Path(path).resolve())
    if key not in _OPEN:
        rec = os.path.join(key, "build.json")
        meta = json.load(open(rec, encoding="utf-8")) if os.path.isfile(rec) else {}
        dirs = dict(meta.get("mesh_dirs") or {})
        hand = os.path.join(key, "handover")             # what the stages made or changed (scn_handover)
        if os.path.isfile(os.path.join(hand, "handover.json")):
            with open(os.path.join(hand, "handover.json"), encoding="utf-8") as f:
                made = json.load(f)["meshes"]
            dirs.update({n: os.path.join(hand, "meshes", n) for n in made
                         if os.path.isfile(os.path.join(hand, "meshes", n, "mesh.json"))})
        _OPEN[key] = SN.Scene.read(key, mesh_dirs=dirs)
    return scn.use(_OPEN[key])


def run(op, args, scene, project=None, timeout=None):
    """Op `op` of the expression namespace or the sample on `scene` (module docstring)."""
    if not is_scene_file(scene):
        return bridge.run(op, args, blend=scene, project=project, timeout=timeout)
    from ..blender import ops_core as OC
    from ..blender import ops_sample as OS
    from ..core import jsonx
    sc = open_scene(scene)
    job = project.to_job() if project is not None else {}
    if op == "q":
        got = OC.query(args, sc, job)
    elif op == "list":
        got = OC.list_names(args, sc)
    elif op == "sample":
        got = OS.sample(args, sc, job)
    elif op == "visibility":
        got = OS.visibility(args, sc, job)
    elif op == "hand_model":
        from ..blender import ops_hand as OH
        got = OH.hand_model(args)                          # on the current scene: `open_scene` made it so
    elif op == "ping":
        s = sc.scene
        got = {"blender": None, "native": True, "file": str(scene), "frame_range": [s.frame_start, s.frame_end],
               "fps": sc.fps, "resolution": [s.render.resolution_x, s.render.resolution_y]}
    else:
        raise ValueError(f"op {op!r} has no native form")
    return json.loads(jsonx.dumps(got, indent=None))      # the values as the bridge hands them over (JSON)


def bounds_over(sc, obs, frames):
    """Natively, the evaluated bound boxes [F, n, 8, 3] float32 (object space, Blender's corner order) of objects
    `obs` on `frames`: what `sc.bounds` gives with the scene on each frame, without putting it there: curves' in one
    `rig.Scene.curves_bounds` (a refused one is the NotModelled `sc.bounds` raises), meshes' (made here or dumped)
    from their evaluated vertices on all the frames in one `sc.sample`, the others' their saved box."""
    from .. import scn
    from .model_rna import NotModelled
    from .scn_native import _CORNERS as ORDER
    F = len(frames)
    out = np.zeros((F, len(obs), 8, 3), np.float32)
    curves = [(j, ob) for j, ob in enumerate(obs) if ob.type == "CURVE"]
    if curves:
        box, refused = sc.sync.scene().curves_bounds([ob.name for _, ob in curves], np.asarray(frames, float))
        for k, (j, ob) in enumerate(curves):
            if ob.name in refused:
                raise NotModelled(f"sc.bounds({ob.name!r})", refused[ob.name])
            out[:, j] = box[:, k]
    meshes = [(j, ob) for j, ob in enumerate(obs) if ob.type == "MESH"
              and (ob._rec["data"] in getattr(sc, "_made", {}) or ob.name in sc.mesh_dirs)]
    if meshes:
        req = scn.Request()
        for _, ob in meshes:
            req.mesh(ob)
        got = sc.sample(req, list(frames))
        order = np.array(ORDER)
        for j, ob in meshes:
            V = got.mesh(ob)
            if V.shape[1]:
                lh = np.stack([V.min(1), V.max(1)], 1)                          # [F, 2, 3]
                out[:, j] = lh[:, order, [0, 1, 2]]
    for j, ob in enumerate(obs):
        if ob.type != "CURVE" and not any(j == m for m, _ in meshes):
            out[:, j] = np.asarray(ob._rec["props"]["bound_box"], np.float32).reshape(8, 3)
    return out


# ---------------------------------------------------------------- the rays (`visibility`) natively
DIRS = np.array(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)), float)   # ops_sample.DIRS
_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
_KEEP = {}                       # (scene, what...): what one check's rays build and the next one's reuse


def _kept(sc, key, make):
    k = (id(sc),) + key
    if k not in _KEEP:
        _KEEP[k] = make()
    return _KEEP[k]


def _dump_mesh(d):
    """A mesh dump's rest vertices [V, 3] float32 and triangles [T, 3] (its corner_vert of its tri_corners: the
    evaluated mesh's loop triangles, as `scn.Geometry.triangles`), read without the rest of the geometry."""
    with open(os.path.join(d, "mesh.json"), encoding="utf-8") as f:
        meta = json.load(f)
    path = os.path.join(d, "mesh.bin")
    raw = np.memmap(path, np.uint8, "r") if os.path.getsize(path) else np.zeros(0, np.uint8)

    def arr(k):
        a = meta["arrays"][k]
        n = int(np.prod(a["shape"]))
        return (np.frombuffer(raw, a["dtype"], n, a["offset"]).reshape(a["shape"]) if n
                else np.zeros(a["shape"], a["dtype"]))
    cv = arr("corner_vert").astype(np.int64)
    return np.array(arr("position"), np.float32), cv[arr("tri_corners")].reshape(-1, 3)


def _key_deltas(g, ob):
    """How far each shape key block moves each vertex at value 1: {block name: |block - its relative key| [V]}."""
    keys = ob.data.shape_keys
    out = {}
    if keys is None or not g.shape_keys:
        return out
    for kb in keys.key_blocks:
        rel = kb.relative_key
        if rel is None or rel.name == kb.name or kb.name not in g.shape_keys or rel.name not in g.shape_keys:
            continue
        out[kb.name] = np.linalg.norm(np.asarray(g.shape_keys[kb.name], float)
                                      - np.asarray(g.shape_keys[rel.name], float), axis=1)
    return out


class _Ob:
    """One geometry object a ray may stop at: `kind` "mesh" (its mesh is its rest mesh: no modifier, no shape key),
    "keys" (shape keys only), "armature" (one Armature modifier through vertex groups, maybe shape keys: bounded by its
    bones), "other" (other modifiers: bounded by its evaluated mesh on every frame), "curve" (a bevelled curve's mesh,
    `rig.Scene.curve_mesh`); `T` its triangles, `V` its rest vertices (meshes)."""

    def __init__(self, sc, ob):
        from .model_rna import NotModelled
        self.ob, self.name = ob, ob.name
        self.why = None                           # why its mesh is not here (None: it is)
        if ob.type == "CURVE":
            self.kind, self.V, self.T = "curve", None, None
            return
        if ob.type != "MESH":
            self.why = f"a {ob.type.lower()} object (no native mesh)"
            return
        mods = list(ob.modifiers)
        keys = ob.data.shape_keys is not None
        d = sc.mesh_dirs.get(ob.name)
        self.sc, self.dump, self.skin = sc, None, None
        try:
            if d is not None and ob._rec["data"] not in getattr(sc, "_made", {}):
                self.dump = d
                self.V, self.T = _dump_mesh(d)
            else:
                g = sc.geometry(ob, cache=True)
                self.V, self.T = np.asarray(g.vertices, np.float32), np.asarray(g.triangles, np.int64).reshape(-1, 3)
        except NotModelled as e:
            self.why = str(e)
            return
        a = mods[0] if len(mods) == 1 and mods[0].type == "ARMATURE" else None
        if not mods:
            self.kind = "keys" if keys else "mesh"
        elif (a is not None and a.object is not None and a.object.type == "ARMATURE" and a.use_vertex_groups
              and not a.use_bone_envelopes and not a.vertex_group and not getattr(a, "use_multi_modifier", False)
              and not getattr(a, "use_deform_preserve_volume", False)):
            self.kind, self.arm = "armature", a.object
        else:
            self.kind = "other"
        if self.kind != "mesh":                   # the evaluator may refuse it (a stage changed it: no hand-over)
            try:
                self.mesh([sc.frame_current])
            except rig.RigError as e:
                self.why = str(e)
                return
        if self.kind in ("keys", "armature"):
            g = sc.geometry(ob, cache=True)
            self.deltas = _key_deltas(g, ob) if keys else {}
            if self.kind == "armature":
                self._bones(g)

    def mesh(self, frames):
        """The evaluated vertices [F, V, 3] float32 on `frames` (object space): a dumped mesh's through its own
        `rig.Scene.skin` (opened once), a mesh made here through `sc.sample`."""
        from .. import scn
        if self.dump is None:
            return self.sc.sample(scn.Request().mesh(self.ob), list(frames)).mesh(self.ob)
        if self.skin is None or self.skin.scene is not self.sc.sync.scene():
            self.skin = self.sc.sync.scene().skin(self.name, self.dump)
        return self.skin.positions(np.asarray(frames, np.float64))

    def reach(self, shapes):
        """How far the shape keys carry each vertex at most over the frames sampled ([V]): the sum over the blocks
        of their `_key_deltas` times the largest |value| the sample `shapes` (scn.Shapes, or None) gave them."""
        r = np.zeros(len(self.V))
        if shapes is not None and len(shapes.value):
            top = np.abs(np.asarray(shapes.value, float)).max(0)
            for k, n in enumerate(shapes.names):
                if n in self.deltas and top[k] > 0:
                    r += top[k] * self.deltas[n]
        return r

    def box(self, reach):
        """The object-space box (lo, hi) of the rest vertices each widened by its `reach`."""
        V = self.V.astype(float)
        return np.array([(V - reach[:, None]).min(0), (V + reach[:, None]).max(0)])

    def _bones(self, g):
        """The armature bound's rest data: the deform bones with weighted vertices, the inverse of each one's rest
        matrix, and which vertex each weight moves (`vid`) by which of them (`col`); the object-space box of the
        vertices no deform bone moves."""
        names = list(g.group_names)
        B = self.arm.data.bones
        start, grp, wt = g.deform
        V = len(start) - 1
        isb = np.array([n in B and B[n].use_deform for n in names] + [False])
        grp = np.asarray(grp, np.int64)
        gi = np.where((grp >= 0) & (grp < len(names)), grp, len(names))
        ok = isb[gi] & (np.asarray(wt) > 0)
        vid = np.repeat(np.arange(V), np.diff(start))[ok]
        gi = gi[ok]
        used = np.unique(gi)
        self.bone_names = [names[k] for k in used]
        col = np.full(len(names) + 1, -1)
        col[used] = np.arange(len(used))
        self.rest_inv = np.linalg.inv(np.array([[list(r) for r in B[n].matrix_local] for n in self.bone_names],
                                               float).reshape(-1, 4, 4))
        self.vid, self.col = vid, col[gi]
        self.free = np.ones(V, bool)
        self.free[vid] = False

    def bone_bounds(self, Wo, A, P, reach):
        """World bounds [F, 2, 3] and the parts' [F, P, 2, 3] (one per bone, one of the unmoved vertices) on the frames of world matrices `Wo` (the object's), `A` (the armature's) and the
        pose matrices `P` [F, B, 4, 4] of `bone_names`, the vertices' keys' `reach` [V]. A vertex the modifier moves
        lands in the hull of its bones'
        rest-to-posed matrices applied to it (the weights normalised), so in the hull of each bone's box of the
        vertices it moves (in the bone's rest space, keys' reach added) carried by its posed matrix; the unmoved
        vertices' box is carried by the object's matrix. None when the object does not keep its place in the
        armature over the frames (its bound is then its evaluated mesh's)."""
        Wo, A = Wo.astype(float), A.astype(float)
        K = np.linalg.solve(A, Wo)                         # the object in the armature's space, per frame
        if not np.allclose(K, K[:1], rtol=0, atol=1e-6):
            return None
        k = K[0]
        Ri = self.rest_inv[self.col]
        p = self.V[self.vid].astype(float) @ k[:3, :3].T + k[:3, 3]
        u = (Ri[:, :3, :3] @ p[:, :, None])[..., 0] + Ri[:, :3, 3]          # in each weight's bone's rest space
        r = (reach[self.vid] * np.linalg.norm(k[:3, :3], 2))[:, None]
        nb = len(self.bone_names)
        lo, hi = np.full((nb, 3), np.inf), np.full((nb, 3), -np.inf)
        np.minimum.at(lo, self.col, u - r)
        np.maximum.at(hi, self.col, u + r)
        local = lo[:, None] + _CORNERS[None] * (hi - lo)[:, None]               # [B, 8, 3]
        M = A[:, None] @ P.astype(float)                                       # [F, B, 4, 4]: bone space to world
        w = local[None] @ np.swapaxes(M[..., :3, :3], -1, -2) + M[..., None, :3, 3]   # [F, B, 8, 3]
        parts = np.stack([w.min(2), w.max(2)], 2)                               # [F, B, 2, 3]
        if self.free.any():
            Vf, rf = self.V[self.free].astype(float), reach[self.free, None]
            f = _world_bounds(np.array([(Vf - rf).min(0), (Vf + rf).max(0)]), Wo)
            parts = np.concatenate([parts, f[:, None]], 1)
        pad = 1e-6 * np.abs(parts).max() + 1e-6                                  # rounding: a cull, never a hit
        parts = parts + np.array([-pad, pad])[:, None]
        return np.stack([parts[:, :, 0].min(1), parts[:, :, 1].max(1)], 1), parts


def _world_corners(box, W):
    """The world places [F, 8, 3] of an object-space box's (lo, hi: [2, 3], or one per frame [F, 2, 3]) eight
    corners carried by world matrices W [F, 4, 4]."""
    box = np.asarray(box, float)
    c = box[..., :1, :] + _CORNERS * (box[..., 1:, :] - box[..., :1, :])
    W = np.asarray(W, float)
    return c @ np.swapaxes(W[:, :3, :3], 1, 2) + W[:, None, :3, 3]


def _world_bounds(box, W):
    """The world bounds [F, 2, 3] (min, max) of an object-space box carried by W [F, 4, 4] (`_world_corners`)."""
    w = _world_corners(box, W)
    return np.stack([w.min(1), w.max(1)], 1)


def _entry(lo, hi, O, Dn, lim):
    """Where each ray (origin O, unit direction Dn, within lim) enters its box (lo, hi), all [R, 3] / [R]: the
    distance (0 from inside), inf when it misses it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / Dn
        t1 = (lo - O) * inv
        t2 = (hi - O) * inv
    t1 = np.where(np.isnan(t1), -np.inf, t1)
    t2 = np.where(np.isnan(t2), np.inf, t2)
    near = np.minimum(t1, t2).max(1)
    far = np.maximum(t1, t2).min(1)
    return np.where((near <= far) & (far >= 0) & (near <= lim), np.maximum(near, 0.0), np.inf)


def _crossed(lo, hi, O, Dn, lim):
    """Whether each ray (origin O, unit direction Dn, within lim) crosses its box (lo, hi), all [R, 3] / [R]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / Dn
        t1 = (lo - O) * inv
        t2 = (hi - O) * inv
    t1 = np.where(np.isnan(t1), -np.inf, t1)
    t2 = np.where(np.isnan(t2), np.inf, t2)
    near = np.minimum(t1, t2).max(1)
    far = np.maximum(t1, t2).min(1)
    return (near <= far) & (far >= 0) & (near <= lim)


def _carried(bvh, W, O, Dn, lim):
    """Rays (world origin O, unit direction Dn, within lim, [R, ...]) cast in an object's space (its tree `bvh`, its
    world matrix per ray W [R, 4, 4]): world distance [R] (inf: no hit) and world normal [R, 3] (outward also
    when W mirrors: the inverse transpose)."""
    Wi = np.linalg.inv(np.asarray(W, float))
    o = (Wi[:, :3, :3] @ O[:, :, None])[..., 0] + Wi[:, :3, 3]
    d = (Wi[:, :3, :3] @ Dn[:, :, None])[..., 0]
    s = np.linalg.norm(d, axis=1)
    r = bvh.ray_cast_many(o, d / s[:, None], lim * s)
    got = r["index"] >= 0
    dist = np.where(got, r["distance"] / s, np.inf)
    n = (np.where(got[:, None], r["normal"], 0.0)[:, None, :] @ Wi[:, :3, :3])[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return dist, n


class Rays:
    """The rays of `visibility` natively (mkmmd.blender.ops_sample.visibility): against the evaluated triangles of
    every geometry object a ray may stop at (in the view layer, not hidden from renders or the camera, not ignored:
    what Blender's walk passes through is left out), with `mkr-rig`'s BVH (`rig.Bvh`), the rays of all the frames
    at once. What is read, in one `sc.sample` over the frames: the objects' world matrices, the shape keys of the
    meshes that have some, the pose of the armatures that deform meshes. An object whose mesh is the same on every
    frame (no modifier; shape keys whose values do not change) and that stands still is in one world-space tree
    (kept for the process: the next check's rays reuse it); one that moves in a tree of its own space, the rays
    carried in; one whose mesh changes (an armature's, other modifiers', shape keys') and a bevelled curve in a tree
    of its frame's mesh, built only on the frames a ray reaches its world bounds, which come without evaluating it:
    an armature's bones' segments widened by the farthest of their vertices (keys' reach added), shape keys' rest
    box widened by their reach, a curve's `curves_bounds` (only other modifiers' meshes are evaluated on every frame
    for their bounds). A ray reaches a bound only short of the nearest hit the trees before it gave; the six rays of
    the camera-inside test reach a changing mesh only on frames where they found the camera inside or one changing
    mesh crosses all six (inside it needs all six hits). A ray's hit is the nearest over them; normals stay outward
    through a mirroring world matrix (the inverse transpose), as Blender's do. An object whose mesh the native scene
    does not give cannot stop a ray: each row names them (`left_out`)."""

    def __init__(self, sc, frames, ignore):
        whole = _kept(sc, ("rays", tuple(frames)), lambda: Rays._whole(sc, frames))
        self.__dict__.update(whole.__dict__)
        self.fixed = [x for x in whole.fixed if x[0].name not in ignore]
        self.changing = [x for x in whole.changing if x[0].name not in ignore]
        self.left_out = [n for n in whole.left_out if n not in ignore]

    @classmethod
    def _whole(cls, sc, frames):
        """What every object gives the rays on `frames`, nothing ignored (kept for the process: the next check's
        rays on the same frames read nothing again)."""
        self = cls.__new__(cls)
        self._build(sc, frames)
        return self

    def _build(self, sc, frames):
        from ..blender.ops_core import active_cameras
        from ..blender.scene_shapes import GEOMETRY
        from .. import scn
        self.sc, self.frames = sc, list(frames)
        self.left_out, self.obs = [], []
        for o in sc.scene.objects:
            if (o.type not in GEOMETRY or o.hide_render or not o.visible_camera
                    or o.hide_viewport):
                continue
            p = _kept(sc, ("ob", o.name), lambda o=o: _Ob(sc, o))
            (self.left_out.append(o.name) if p.why else self.obs.append(p))
        self.cams = active_cameras(sc, self.frames)
        req = scn.Request()
        for p in self.obs:
            req.world(p.ob)
            if p.kind in ("keys", "armature") and p.ob.data.shape_keys is not None:
                req.shapes(p.ob)
            if p.kind == "armature":
                req.world(p.arm).bones(p.arm, p.bone_names, matrix=True)
        for n in {c.name for c in self.cams if c is not None}:
            req.world(n)
        got = sc.sample(req, self.frames)
        self.C = np.array([got.matrix_world(c.name)[i][:3, 3] if c is not None else np.full(3, np.nan)
                           for i, c in enumerate(self.cams)], float)
        self.W = {p.name: got.matrix_world(p.ob) for p in self.obs}
        self.fixed = []                          # (p, its mesh, world bounds [F, 2, 3]): the same mesh on every frame
        self.changing = []                       # (p, world bounds [F, 2, 3], its parts' [F, P, 2, 3] or None)
        curves = [p for p in self.obs if p.kind == "curve"]
        for p in self.obs:
            W = self.W[p.name]
            if p.kind == "keys":
                k = got.shapes(p.ob).value
                if not (k == k[:1]).all():
                    if len(p.V):
                        self.changing.append((p, _world_bounds(p.box(p.reach(got.shapes(p.ob))), W), None))
                    continue
                V = _kept(sc, ("keys", p.name, k[0].tobytes()), lambda p=p: p.mesh(self.frames[:1])[0])
            elif p.kind == "mesh":
                V = p.V
            elif p.kind == "armature":
                b = got.bones(p.arm)
                P = b.matrix[:, [b.index(n) for n in p.bone_names]]
                keys = got.shapes(p.ob) if p.ob.data.shape_keys is not None else None
                bb = p.bone_bounds(W, got.matrix_world(p.arm), P, p.reach(keys))
                if bb is None:                            # it leaves its place in the armature: its mesh's bounds
                    m = p.mesh(self.frames)
                    bb = _world_bounds(np.stack([m.min(1), m.max(1)], 1), W), None
                self.changing.append((p,) + bb)
                continue
            elif p.kind == "other":                       # bounds the scene's values cannot give: evaluated
                m = p.mesh(self.frames)
                if m.shape[1]:
                    self.changing.append((p, _world_bounds(np.stack([m.min(1), m.max(1)], 1), W), None))
                continue
            else:
                continue
            if len(V) and len(p.T):
                self.fixed.append((p, V, _world_bounds(np.array([V.min(0), V.max(0)], float), W)))
        if curves:
            rs = sc.sync.scene()
            box, refused = rs.curves_bounds([p.name for p in curves], np.asarray(self.frames, float), of="mesh")
            for j, p in enumerate(curves):
                if p.name in refused:
                    self.left_out.append(p.name)
                    continue
                c = np.asarray(box[:, j], float)                                  # [F, 8, 3] object space
                self.changing.append((p, _world_bounds(np.stack([c.min(1), c.max(1)], 1), self.W[p.name]), None))

    def _tree(self, p, V):
        """A fixed mesh's tree in its own space (built on the first ray that reaches it; kept for the process)."""
        return _kept(self.sc, ("tree", p.name, id(V)), lambda: rig.Bvh(V.astype(float), None, p.T))

    def _reaches(self, j, O, Dn, near, rf):
        """Which rays reach changing object j's bounds on their frame (its parts' when it has some)."""
        _, bb, parts = self.changing[j]
        c = _crossed(bb[rf, 0], bb[rf, 1], O, Dn, near)
        if parts is not None and c.any():
            s = np.flatnonzero(c)
            P = parts[rf[s]]                                                  # [n, P, 2, 3]
            n = P.shape[1]
            hit = _crossed(P[:, :, 0].reshape(-1, 3), P[:, :, 1].reshape(-1, 3), np.repeat(O[s], n, 0),
                           np.repeat(Dn[s], n, 0), np.repeat(near[s], n)).reshape(-1, n).any(1)
            c[s[~hit]] = False
        return c

    def _meshes(self, p, frames):
        """Object `p`'s evaluated mesh on `frames` (indices into self.frames): [(vertices [V, 3], triangles)]."""
        fr = [self.frames[i] for i in frames]
        if p.kind != "curve":
            m = p.mesh(fr)
            return [(m[k], p.T) for k in range(len(fr))]
        pos, tri, n = self.sc.sync.scene().curve_mesh(p.name, np.asarray(fr, float))
        return [(pos[k, :n[k, 0]], tri[k, :n[k, 1]].astype(np.int64)) for k in range(len(fr))]

    def rows(self, pts):
        F = len(self.frames)
        O, Dn, lim, rf, n_pts = [], [], [], [], []
        for i in range(F):                                    # the rays: to the points, then the six directions
            c = self.C[i]
            P = np.asarray(pts[i], float).reshape(-1, 3)
            d = P - c
            dist = np.linalg.norm(d, axis=1)
            live = dist >= 1e-6
            n_pts.append(int(live.sum()))
            Dn.append(np.concatenate([d[live] / dist[live, None], DIRS]))
            lim.append(np.concatenate([dist[live], np.full(6, np.inf)]))
            rf.append(np.full(n_pts[-1] + 6, i))
        Dn, lim, rf = np.concatenate(Dn), np.concatenate(lim), np.concatenate(rf)
        O = self.C[rf]
        R = len(rf)
        start = np.concatenate([[0], np.cumsum(np.array(n_pts) + 6)])
        six = np.zeros(R, bool)
        for i in range(F):
            six[start[i + 1] - 6:start[i + 1]] = True
        names = [c[0].name for c in self.fixed] + [c[0].name for c in self.changing]
        who, best, nrm = np.full(R, -1), np.full(R, np.inf), np.zeros((R, 3))

        def take(sel, dt, nt, j):                             # the nearer hits of object j on rays `sel`
            m = dt < best[sel]
            s = sel[m]
            best[s], nrm[s], who[s] = dt[m], nt[m], j

        first = [_entry(bb[rf, 0], bb[rf, 1], O, Dn, lim).min(initial=np.inf) for _, _, bb in self.fixed]
        for j in np.argsort(first, kind="stable"):            # the nearest first: their hits cut the others' rays
            p, V, bb = self.fixed[j]
            sel = np.flatnonzero(_entry(bb[rf, 0], bb[rf, 1], O, Dn, np.minimum(lim, best)) < np.inf)
            if len(sel):
                dt, nt = _carried(self._tree(p, V), self.W[p.name][rf[sel]], O[sel], Dn[sel], lim[sel])
                take(sel, dt, nt, j)
        base = len(self.fixed)
        if self.changing:
            trees = {}                                    # (object, frame): its tree of the frame's mesh

            def cast(j, sel):                             # changing object j's frame meshes against rays `sel`
                p = self.changing[j][0]
                fs = np.unique(rf[sel])
                todo = [f for f in fs if (j, f) not in trees]
                for f, (v, t) in zip(todo, self._meshes(p, todo) if todo else ()):
                    trees[j, f] = rig.Bvh(np.asarray(v, float), None, t) if len(v) and len(t) else None
                for f in fs:
                    if trees[j, f] is not None:
                        s = sel[rf[sel] == f]
                        dt, nt = _carried(trees[j, f], self.W[p.name][rf[s]], O[s], Dn[s], lim[s])
                        take(s, dt, nt, base + j)
            near = np.minimum(lim, best)
            cross = [self._reaches(j, O, Dn, near, rf) for j in range(len(self.changing))]
            first = ~six | self._inside(who, nrm, six, start, F)[rf]    # the points' rays; six an inside may lose
            for j, c in enumerate(cross):
                cast(j, np.flatnonzero(c & first))
            later = []                                    # the other frames' six: only a mesh all six reach makes one
            for j, c in enumerate(cross):
                all6 = c[six].reshape(F, 6).all(1)
                sel = np.flatnonzero(c & ~first & all6[rf])
                cast(j, sel)
                later.append(sel)
            now = self._inside(who, nrm, six, start, F)[rf] & ~first   # inside one of them: the others may turn it
            for j, c in enumerate(cross):
                done = np.zeros(R, bool)
                done[later[j]] = True
                cast(j, np.flatnonzero(c & now & ~done))
        inside = self._inside(who, nrm, six, start, F)
        rows = []
        for i, f in enumerate(self.frames):
            a = start[i]
            by = {}
            for h in who[a:a + n_pts[i]]:
                if h >= 0:
                    by[names[h]] = by.get(names[h], 0) + 1
            rows.append({"frame": f, "points": len(pts[i]), "blocked": int(sum(by.values())), "by": by,
                         "camera": self.cams[i].name, "inside": names[who[start[i + 1] - 1]] if inside[i] else None,
                         "left_out": self.left_out})
        return rows

    @staticmethod
    def _inside(who, nrm, six, start, F):
        """Per frame: its six rays all hit back faces of one object."""
        w = who[six].reshape(F, 6)
        back = (nrm[six].reshape(F, 6, 3) * DIRS[None]).sum(2) > 0
        return (w >= 0).all(1) & back.all(1) & (w == w[:, :1]).all(1)
