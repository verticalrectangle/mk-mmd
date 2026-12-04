"""The native backend of the scene interface (mkmmd.scn): no Blender. The scene is the scene file's model
(`mkmmd.native.model.Scene`: handles under Blender's names, its defaults and unique names) and the verbs compute with
`mkr-rig` in this process (`mkmmd.native.rig`: the evaluator, F-curves, skin) and numpy.

    sc = scn_native.Scene.read(DIR)          # a scene file (a stage dump, a saved native scene)
    scn.use(sc)                              # what `scn.current()` gives the helpers
    got = sc.sample(req, frames)             # the evaluator, synchronised to the model (scn_sync.Sync)
    sc.save(OUT)                             # the scene file

What Blender's frame change does to stored data is owed after `sample` and `goto` and paid lazily (`stand`): before
the first handle read of a stored value (the model's `before_read`), `world`, `place`, `save`: the animated
properties and the objects' stored matrices and saved bounds take the values of the frame the scene stands on
(scn_sync.Sync.settle). A stage that only keys and samples never pays it.

Refused (`NotModelled`, naming what is missing): materials beyond their name, colour and the Principled values
`make` sets (no node trees); `view`; `key_insert`; `files`; a part missing, stale or made without its `returns`
(Blender makes it); `mesh` / `geometry` of a scene mesh without its mesh dump (`mesh_dirs`)."""

import json
import math
import os
import time

import numpy as np

from .. import scn
from ..scn import xf
from . import model as M
from . import rig
from .model_rna import NotModelled
from . import scn_sync as SY
from .scn_sync import Sync, basis


_CORNERS = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))


class Store:
    """A `bpy.data` collection the scene file does not hold (materials, node groups): by name, Blender's order."""

    def __init__(self):
        self._d = {}

    def __getitem__(self, k):
        if isinstance(k, int):
            return list(self)[k]
        return self._d[k]

    def get(self, k, d=None):
        return self._d.get(k, d)

    def __contains__(self, k):
        return (k if isinstance(k, str) else getattr(k, "name", None)) in self._d

    def __iter__(self):
        return iter(sorted(self._d.values(), key=lambda x: M.order_key(x.name)))

    def __len__(self):
        return len(self._d)

    def keys(self):
        return [x.name for x in self]

    def values(self):
        return list(self)

    def items(self):
        return [(x.name, x) for x in self]

    def add(self, x):
        self._d[x.name] = x
        return x

    def remove(self, x, **_):
        self._d.pop(x if isinstance(x, str) else x.name, None)


class Scene(scn.Scene):
    """The native scene. `model`: a `mkmmd.native.model.Scene`; `ctx`: the build's context (or None);
    `mesh_dirs`: {mesh object name: its mesh dump folder} for `mesh` / `geometry` of the scene's own meshes."""

    runtime_dir = None

    def __init__(self, model, ctx=None, mesh_dirs=None, parts_dir=None):
        self.m = model
        self.parts_dir = parts_dir         # the part folders (else `<ctx.cache>/parts`)
        self._code_memo = {}
        self.merged = []                   # [(part folder, merge's {kind: {part name: scene name}})] in order
        self.ctx = ctx
        self.sync = Sync(model)
        self.node_groups = Store()
        self.principled = {}       # material name -> the Principled values `make` set (no node tree in the file)
        self.mesh_dirs = dict(mesh_dirs or {})
        self._made = {}            # mesh datablock name -> the core.shell.Mesh it was made of
        self._geo_cache = {}       # geometry read before (`geometry(cache=True)`)
        self.part_origin = {}      # (collection, scene name) -> (kind, part name, name in the part): partmaker
        self._mat_names = {}       # mesh/curve datablock name -> its slots' material names
        self._settled = None       # (frame, model version) of the last write-back
        self._debts = []           # frame changes whose write-back is owed (`stand`): [(frame, pinned rig, scope)]
        self._new_fc = set()       # F-curve records `key` made
        self.times = {"sample": 0.0, "samples": 0, "settle": 0.0}

    @classmethod
    def read(cls, path, ctx=None, mesh_dirs=None, parts_dir=None):
        return cls(M.Scene.read(path), ctx, mesh_dirs, parts_dir)

    # the collections (bpy.data's)
    objects = property(lambda self: self.m.objects)
    armatures = property(lambda self: self.m.armatures)
    actions = property(lambda self: self.m.actions)
    collections = property(lambda self: self.m.collections)
    meshes = property(lambda self: self.m.meshes)
    curves = property(lambda self: self.m.curves)
    cameras = property(lambda self: self.m.cameras)
    lights = property(lambda self: self.m.lights)
    shape_keys = property(lambda self: self.m.shape_keys)
    materials = property(lambda self: self.m.materials)

    @property
    def scene(self):
        return self.m.scene

    @property
    def frame_current(self):
        return int(self.m._doc["scene"]["frame_current"])

    @property
    def filepath(self):
        return self.m.path or ""

    @property
    def fps(self):
        return self.m.fps

    # ---------------------------------------------------------------------------------------------- evaluation
    def sample(self, req, frames, memo=None, then=None, scoped=True):
        t0 = time.perf_counter()
        keep = self.frame_current
        fr = np.asarray(frames, np.float64).ravel()
        F = len(fr)
        d = req.describe()
        obs = self.m.objects
        for o in req.objects():
            if o not in obs:
                raise KeyError(f"sample: no object {o!r}")
        names = {}
        arms = {}
        lengths = {}
        for a, bn, *_ in d["bones"]:
            pbs = [pb.name for pb in obs[a].pose.bones]
            if bn is not None:
                bad = [b for b in bn if b not in set(pbs)]
                if bad:
                    raise KeyError(f"sample: armature {a!r} has no bones {bad}")
            names[a] = pbs if bn is None else list(bn)
            arms[a] = names[a]
            lengths[a] = {b["name"]: b["length"] for b in self.m.armatures[obs[a]._rec["data"]]._rec["bones"]}
        keyblocks = {}
        for o, kn in d["shapes"]:
            key = obs[o].data.shape_keys
            if key is None:
                raise KeyError(f"sample: object {o!r} has no shape keys")
            kbs = [kb.name for kb in key.key_blocks]
            names[("shapes", o)] = kbs if kn is None else list(kn)
            keyblocks[o] = (key.name, [kbs.index(k) for k in names[("shapes", o)]])
        # objects whose matrix_world is read: asked, and the armatures whose bones' tails or heads are
        wobs = list(dict.fromkeys(d["world"] + d["basis"]))
        props = [tuple(k) for k in d["props"]]
        slots, stored = [], {}
        animated = self.sync.animated() if (d["props"] or d["basis"]) else ()
        for o, p in props:
            s = ("objects", o, f'["{p}"]', 0)
            if s in animated:
                slots.append(s)
            else:
                stored[(o, p)] = float(obs[o]._rec["custom"][p])
        basis_slots = {o: self._channel_slots(obs[o], animated) for o in d["basis"]}
        for o, ch in basis_slots.items():
            slots.extend(s for s, _ in ch if s is not None)
        slots = list(dict.fromkeys(slots))
        request = {"objects": wobs, "armatures": arms, "shape_keys": list(dict.fromkeys(k for k, _ in keyblocks.values())),
                   "hide_render": list(d["hidden"]), "slots": slots}
        world, bones, shapes, hidden, pvals, basis_out = {}, {}, {}, {}, {}, {}
        if F and (wobs or arms or keyblocks or d["hidden"] or slots):
            s = self.sync.sampler(repr(sorted(request.items(), key=lambda kv: kv[0])), **request)
            self._check_unsupported(s, req)
            got = s.sample(fr)
        else:
            got = {}
        if wobs:
            W = got["objects"]
            for i, o in enumerate(wobs):
                if o in d["world"]:
                    world[o] = W[:, i].astype(np.float32)
        for a, bn, mat, head, tail in d["bones"]:
            B = got["bones"][a]
            heads = tails = None
            if head or tail:
                heads = B[:, :, :3, 3]
            if tail:
                L = np.array([lengths[a][b] for b in names[a]], np.float64)
                tails = heads + B[:, :, :3, 1] * L[None, :, None]
            bones[a] = scn.Bones(names[a], B.astype(np.float32) if mat else None,
                                 heads.astype(np.float32) if head else None,
                                 tails.astype(np.float32) if tail else None)
        for o, (k, at) in keyblocks.items():
            v = got["shape_keys"][k] if F else np.zeros((0, len(at)))
            shapes[o] = scn.Shapes(names[("shapes", o)], v[:, at].astype(np.float32))
        for i, o in enumerate(d["hidden"]):
            hidden[o] = got["hide_render"][:, i].copy() if F else np.zeros(0, bool)
        si = {s: i for i, s in enumerate(slots)}
        for o, p in props:
            if (o, p) in stored:
                pvals[(o, p)] = np.full(F, stored[(o, p)], np.float64)
            else:
                pvals[(o, p)] = got["slots"][:, si[("objects", o, f'["{p}"]', 0)]].astype(np.float64)
        for o, ch in basis_slots.items():
            basis_out[o] = self._basis_frames(obs[o], ch, got.get("slots"), si, F)
        meshes = {o: self._mesh_frames(obs[o], fr) for o in d.get("meshes", ())}
        out = scn.Sample(fr, world, bones, shapes, hidden, pvals, basis_out, meshes)
        self.times["sample"] += time.perf_counter() - t0
        self.times["samples"] += 1
        if then == "last":                         # the walk ended on its last frame inside Blender's scope.only:
            if F:                                  # only what it evaluated took that frame's values
                self._stand_on(fr[-1])
                self._owe(SY.depends(self.m, req.objects()))
            return out
        self._stand_on(keep if then is None else then)
        self._owe()                                # stored values follow lazily (`stand`)
        return out

    def _stand_on(self, frame):
        """The frame the scene stands on (the record: the evaluator does not read it, so no change to hand over)."""
        self.m._doc["scene"]["frame_current"] = int(frame)

    def _owe(self, scope=None):
        """A frame change happened: the stored values are brought to it before anything reads or changes them
        (the model's hook), as the scene was then: its evaluator's version is pinned (keys written after the frame
        change do not reach the stored values, as in Blender). `scope`: only those objects were evaluated (a walk
        ended inside scope.only): owed after what was owed before, which a whole frame change replaces."""
        debt = (self.frame_current, self.sync.scene().pin(), scope)
        self._debts = [debt] if scope is None else self._debts + [debt]   # ("update": matrices and bounds only)
        self.m.before_read = self.stand

    @staticmethod
    def _check_unsupported(s, req):
        if s.unsupported:
            asked = set(req.objects())
            hit = [u for u in s.unsupported if any(f"'{o}'" in u or f'"{o}"' in u for o in asked)]
            if hit:
                raise NotModelled(f"sample: {hit[0]}", "the evaluator does not support it")

    def _channel_slots(self, ob, animated):
        """[(slot or None, (path, index, stored value))] of an object's channels (location, its rotation, scale)."""
        r = ob._rec
        mode = r["rotation_mode"]
        rot = ("rotation_quaternion", 4) if mode == "QUATERNION" else ("rotation_axis_angle", 4) \
            if mode == "AXIS_ANGLE" else ("rotation_euler", 3)
        out = []
        for path, n in (("location", 3), rot, ("scale", 3)):
            cur = list(r[path])
            for i in range(n):
                s = ("objects", ob.name, path, i)
                out.append((s if s in animated else None, (path, i, float(cur[i]))))
        return out

    def _basis_frames(self, ob, ch, vals, si, F):
        r = ob._rec
        out = np.empty((F, 4, 4), np.float32)
        col = [(si[s] if s is not None else None, v) for s, (_, _, v) in ch]
        for f in range(F):
            x = [vals[f, i] if i is not None else v for i, v in col]
            nrot = len(x) - 6
            out[f] = basis(r, x[:3], x[3:3 + nrot], x[3 + nrot:])
        return out

    def stand(self):
        """Bring the stored values to the frame changes owed (`_owe`), in order, as Blender's frame changes left
        them (every animated or driven property, every object's stored matrices, the saved bounds of what was
        evaluated): done lazily, once, before what reads or changes stored values (`save`, `world`, `place`, the
        model's hook), never by `sample` itself."""
        if not self._debts:
            return
        debts, self._debts = self._debts, []
        self.m.before_read = None
        t0 = time.perf_counter()
        for f, pinned, scope in debts:
            key = (f, pinned.version, self.sync.mark)
            if scope is None and self._settled == key:
                continue
            if scope == "update":
                self.sync.settle(f, pinned, None, values=False)
                self._bounds(f, pinned, None)
            else:
                self.sync.settle(f, pinned, scope)    # neither writes a change (the model's mark stands)
                self._bounds(f, pinned, scope)
            self._settled = key if scope is None else None
        self.times["settle"] += time.perf_counter() - t0
        self.times["settles"] = self.times.get("settles", 0) + 1

    def _bounds(self, f, rs, scope=None):
        """The evaluated bounds Blender saves: a mesh made here (its vertices: no modifier, no key), a curve object
        (`rig.Scene.curve_bounds`); a curve's auto texspace from its control points (Blender's numbers: the points'
        box centre, half its size plus 1)."""
        boxes, curves = {}, []
        for o in self.m.objects:
            r = o._rec
            p = r["props"]
            if "bound_box" not in p or not r.get("in_scene", True) or (scope is not None and o.name not in scope):
                continue
            if r["type"] == "MESH" and r["data"] not in self._made:
                d = self.mesh_dirs.get(o.name)
                deformed = any(md["type"] == "ARMATURE" for md in r["modifiers"]) or \
                    self.m.meshes[r["data"]]._rec.get("shape_keys")
                if d is None or not deformed:
                    continue                      # unchanged data: its saved bounds stand
                try:
                    boxes[o.name] = (r, rs.skin(o.name, d).bound_box(np.array([float(f)]))[0])
                except rig.RigError as e:
                    self.sync.unsettled[("objects", o.name, "bound_box")] = str(e)
                continue
            if r["type"] == "MESH":
                made = self._made.get(r["data"])
                V = np.asarray(made.V, np.float32)
                lo, hi = (V.min(0), V.max(0)) if len(V) else (np.zeros(3, np.float32),) * 2
                x, y, z = zip(lo, hi)
                boxes[o.name] = (r, np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32))
            elif r["type"] == "CURVE":
                self._texspace(o.data)
                curves.append((o.name, r))
        if curves:                                # every moving curve's bevel mesh bounds in one pass
            got, refused = rs.curves_bounds([n for n, _ in curves], float(f))
            for (n, r), box in zip(curves, got):
                if n in refused:
                    self.sync.unsettled[("objects", n, "bound_box")] = refused[n]
                else:
                    boxes[n] = (r, box)
        for r, box in boxes.values():
            r["props"]["bound_box"] = [float(c) for c in box.ravel()]
        # every object's dimensions: its box's far corner minus its near one times its world matrix's column
        # lengths (Blender's numbers, 2 golden dumps: a child of a scaled parent measures scaled; an armature's
        # reversed box negative)
        for o in self.m.objects:
            r = o._rec
            p = r["props"]
            if "dimensions" not in p or "bound_box" not in p or (scope is not None and o.name not in scope):
                continue
            box = np.asarray(p["bound_box"], np.float32).reshape(8, 3)
            W = np.asarray(r["matrix_world"], np.float32).reshape(4, 4)
            size = np.sqrt((W[:3, :3].astype(np.float64) ** 2).sum(0))
            p["dimensions"] = [float(v) for v in ((box[6] - box[0]) * size).astype(np.float32)]   # signed: a box
            #                                                     whose corners are reversed measures negative

    @staticmethod
    def _texspace(cu):
        p = cu._rec["props"]
        if not p.get("use_auto_texspace", True) or "texspace_location" not in p:
            return
        P = [pt["co"][:3] for s in cu._rec["splines"] for pt in s["points"]]
        if not P:
            return
        P = np.asarray(P, np.float32)
        lo, hi = P.min(0), P.max(0)
        p["texspace_location"] = [float(v) for v in ((lo + hi) * np.float32(0.5)).astype(np.float32)]
        p["texspace_size"] = [float(v) for v in ((hi - lo) * np.float32(0.5) + np.float32(1)).astype(np.float32)]

    def update(self):
        """Blender's `view_layer.update()`: no frame change, but every object's stored matrix and the saved bounds
        follow the stored channels: owed (`stand`) at the frame the scene is on."""
        self._owe(scope="update")

    def goto(self, frame):
        self._stand_on(frame)
        self._owe()

    def world(self, ob):
        f = self.frame_current
        self.stand()
        W = self._read(scn.Request().world(ob), [f]).matrix_world(ob)[0]
        return xf.Matrix(W.tolist())

    def _read(self, req, frames):
        """`sample` as a read where the scene stands (no frame change owed after it: Blender's backend reads
        `matrix_world` there without one)."""
        debts, hook = self._debts, self.m.before_read
        try:
            return self.sample(req, frames)
        finally:
            self._debts, self.m.before_read = debts, hook

    def _parent_matrix(self, ob):
        """The matrix a child's `matrix_parent_inverse @ matrix_basis` is carried by, where the scene stands."""
        p = ob.parent
        if p is None:
            return np.eye(4)
        f = self.frame_current
        pt = ob.parent_type
        if pt == "OBJECT":
            return self._read(scn.Request().world(p), [f]).matrix_world(p)[0].astype(np.float64)
        if pt == "BONE":
            b = ob.parent_bone
            got = self._read(scn.Request().world(p).bones(p, [b], matrix=True), [f])
            B = got.bones(p).matrix[0, 0].astype(np.float64)
            bone = p.data.bones[b]
            if bone.use_relative_parent:            # the bone's move from rest
                T = np.linalg.inv(np.array(bone.matrix_local, np.float64))
            else:                                   # the bone's tail
                T = np.eye(4)
                T[1, 3] = bone.length
            return got.matrix_world(p)[0].astype(np.float64) @ B @ T
        raise NotModelled(f"place: a parent of type {pt!r}", "object and bone parents only")

    def place(self, ob, matrix, frame=None):
        keep = self.frame_current
        if frame is not None:
            self.goto(frame)
        self.stand()
        P = self._parent_matrix(ob)
        PI = np.array(ob.matrix_parent_inverse, np.float64)
        B = np.linalg.solve(P @ PI, np.asarray(matrix, np.float64))
        ob.matrix_basis = xf.Matrix(B.tolist())       # the model decomposes it as Blender does (deltas)
        if frame is not None:
            self.goto(keep)

    # ---------------------------------------------------------------------------------------------- meshes
    def mesh(self, ob, frame=None, tag=False):
        f = self.frame_current if frame is None else int(frame)
        W = self._read(scn.Request().world(ob), [f]).matrix_world(ob)[0]
        g = self.geometry(ob, cache=True)
        V = self._mesh_frames(ob, np.array([float(f)]))[0]
        return scn.Mesh(V, g.triangles, g.triangle_polygon, W, f, g.loop_start, g.loop_total, g.loops)

    def _mesh_frames(self, ob, fr):
        """`ob`'s evaluated vertices [F, V, 3] float32 on frames `fr` (object space)."""
        r = ob._rec
        made = self._made.get(r["data"]) if r["type"] == "MESH" else None
        if made is not None and not r["modifiers"] and self.m.meshes[r["data"]]._rec.get("shape_keys") is None:
            V = self._made_geometry(r["data"]).vertices
            return np.broadcast_to(V, (len(fr), len(V), 3)).copy()
        d = self.mesh_dirs.get(ob.name)
        if d is None:
            raise NotModelled(f"the evaluated mesh of {ob.name!r}", "no mesh dump for it (Scene(mesh_dirs=...))")
        return self.sync.scene().skin(ob.name, d).positions(np.asarray(fr, np.float64))

    def geometry(self, ob, cache=False):
        """The rest mesh (scn.Geometry): a mesh made here from its arrays, a part's from its mesh dump (`mesh_dirs`),
        with the key blocks and attributes written here. `cache`: the one read before, unless its datablock or
        counts changed."""
        name = ob._rec["data"]
        if name in self._made:
            return self._made_geometry(name)
        d = self.mesh_dirs.get(ob.name)
        if d is None:
            raise NotModelled(f"sc.geometry({ob.name!r})", "no mesh dump for it (Scene(mesh_dirs=...))")
        key = (ob.name, name, d)
        g = self._geo_cache.get(key) if cache else None
        if g is None:
            g = self._geo_cache[key] = _geometry_from_dump(d)
        return g

    def _made_geometry(self, name):
        g = self._geo_cache.get(("made", name))
        if g is not None:
            return g
        made = self._made[name]
        V = np.asarray(made.V, np.float32)
        Q, Tq = np.asarray(made.Q, np.int64), np.asarray(made.T, np.int64)
        nq, nt = len(Q), len(Tq)
        loops = np.concatenate([Q.ravel(), Tq.ravel()]).astype(np.int32)
        lt = np.concatenate([np.full(nq, 4), np.full(nt, 3)]).astype(np.int32)
        ls = (np.cumsum(lt) - lt).astype(np.int32)
        roles = np.concatenate([made.Qm, made.Tm]).astype(np.int64)
        used = np.unique(roles)
        T, P = _triangles(made)
        area, centre = _polygon_area_centre(V, ls, lt, loops)
        uv = {} if made.UV is None else {"UVMap": np.asarray(made.UV, np.float32)[loops]}
        g = scn.Geometry(vertices=V, loop_start=ls, loop_total=lt, loops=loops, triangles=T, triangle_polygon=P,
                         edges=_edges(ls, lt, loops), material_index=np.searchsorted(used, roles).astype(np.int32),
                         polygon_area=area, polygon_center=centre, weights={}, group_names=[],
                         deform=(np.zeros(len(V) + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)),
                         shape_keys={}, uv=uv, materials=list(self._mat_names.get(name, [])))
        self._geo_cache[("made", name)] = g
        return g

    def view(self, cam, frames, points, size=None):
        raise NotModelled("sc.view", "the camera projection is not in the native backend yet")

    # ---------------------------------------------------------------------------------------------- animation
    def _action(self, owner, name=None):
        ad = owner.animation_data or owner.animation_data_create()
        if ad.action is None:
            ad.action = self.m.actions.new(name or f"{owner.name}_act")
        return ad.action

    def _fc(self, owner, path, index, group=None, create=True):
        if _is_strip(owner):
            fc = owner.fcurves.find(path, index=index)
            if fc is None and create:
                raise NotModelled(f"strip {owner.name!r} curve {path!r}", "set use_animated_influence first")
            return fc
        if not create:
            ad = getattr(owner, "animation_data", None)
            act = ad.action if ad is not None else None
            return act.fcurves.find(path, index=index) if act is not None else None
        act = self._action(owner)
        fc = act.fcurves.find(path, index=index)
        if fc is None:
            fc = act.fcurves.new(path, index=index, action_group=group) if group else act.fcurves.new(path, index=index)
            self._new_fc.add(id(fc._rec))
        return fc

    def key(self, owner, path, index, frames, values, interp="BEZIER", replace=True, group=None, extrapolation=None):
        fc = self._fc(owner, path, index, group)
        frames = np.asarray(frames, float).ravel()
        values = np.asarray(values, float).ravel()
        if not replace and len(fc.keyframe_points):
            old = np.empty(2 * len(fc.keyframe_points))
            fc.keyframe_points.foreach_get("co", old)
            of, ov = old[0::2], old[1::2]
            keep = (of < frames.min() - 1e-6) | (of > frames.max() + 1e-6)
            frames = np.concatenate([of[keep], frames])
            values = np.concatenate([ov[keep], values])
            order = np.argsort(frames, kind="stable")
            frames, values = frames[order], values[order]
        kp = fc.keyframe_points
        kp.clear()
        kp.add(len(frames))
        co = np.empty(2 * len(frames))
        co[0::2], co[1::2] = frames, values
        kp.foreach_set("co", co)
        kp.foreach_set("interpolation", np.full(len(frames), scn.INTERP[interp], np.uint8))
        if interp == "BEZIER":
            codes = self.m._codes["handle_type"]["AUTO_CLAMPED"]
            kp.foreach_set("handle_left_type", np.full(len(frames), codes, np.uint8))
            kp.foreach_set("handle_right_type", np.full(len(frames), codes, np.uint8))
        fc.update()                             # sorted, near keys merged, handles computed (Blender's update)
        if extrapolation is not None:
            fc.extrapolation = extrapolation
        if id(fc._rec) in self._new_fc:
            # `fcurves.new` sets neither DISCRETE_VALUES nor INT_VALUES. The scene file says false on a float
            # property; on another, null where no segment (keys that differ, the left one not constant) shows them
            o = fc._own()
            seg = (o.co[1:, 1] != o.co[:-1, 1]) & (o.ip[:-1] != self.m._codes["interpolation"]["CONSTANT"])
            hook, self.m.before_read = self.m.before_read, None      # the type of a value, not the value: owed
            try:                                                     # write-backs do not change a type
                isf = _is_float(owner, path, index)
            finally:
                self.m.before_read = hook
            fc._rec["discrete"] = fc._rec["integer"] = False if isf or seg.any() else None
        return fc

    def keys(self, owner, path, index=0):
        fc = self._fc(owner, path, index, create=False)
        if fc is None:
            return None
        return _keys_of(fc)

    def put(self, owner, path, index, keys):
        fc = self._fc(owner, path, index, create=False)
        if fc is None:
            raise KeyError(f"put: {owner.name!r} has no curve {path}[{index}]")
        n = len(keys)
        kp = fc.keyframe_points
        kp.clear()
        kp.add(n)
        kp.foreach_set("co", np.stack([keys.frame, keys.value], 1).ravel())
        kp.foreach_set("interpolation", np.asarray(keys.interpolation, np.uint8))
        kp.foreach_set("handle_left", np.asarray(keys.handle_left, float).ravel())
        kp.foreach_set("handle_right", np.asarray(keys.handle_right, float).ravel())
        for attr in ("handle_left_type", "handle_right_type", "easing"):
            v = getattr(keys, attr, None)
            if v is not None:
                kp.foreach_set(attr, np.asarray(v, np.uint8))
        fc.update()
        return fc

    def curve(self, owner, path, index, frames):
        fc = self._fc(owner, path, index, create=False)
        if fc is None:
            return None
        if len(fc.modifiers):
            raise NotModelled(f"sc.curve({path!r}): F-curve modifiers", "mkr-rig's fcurve takes none through rig.py")
        rec = fc._rec
        k = _keys_of(fc)
        at = np.asarray(frames, np.float64).ravel()
        if len(k) == 0:
            return np.zeros(len(at))
        h = np.concatenate([k.handle_left, k.handle_right], 1)
        return rig.curve_eval(k.frame, k.value, k.interpolation, at, handles=h, extrapolation=k.extrapolation,
                              discrete=bool(rec.get("discrete")), integer=bool(rec.get("integer")))

    def key_insert(self, owner, path, frame, index=-1):
        raise NotModelled("sc.key_insert", "Blender's inserted-key defaults are not recorded for the native backend")

    def drive(self, owner, path, index=None, kind="SCRIPTED", expression="", variables=()):
        fc = owner.driver_add(path, index) if index is not None else owner.driver_add(path)
        d = fc.driver
        d.type = kind
        for name, idb, data_path in variables:
            v = d.variables.new()
            v.name, v.type = name, "SINGLE_PROP"
            t = v.targets[0]
            t.id_type = getattr(idb, "ID_TYPE", "OBJECT")
            t.id, t.data_path = idb, data_path
        if kind == "SCRIPTED":
            d.expression = expression
        return fc

    # ---------------------------------------------------------------------------------------------- things
    def _users(self, data):
        return sum(1 for o in self.m.objects if o._rec.get("data") == data.name and _data_kind(o) == data.KIND)

    def _purge(self, name):
        o = self.m.objects.get(name)
        if o is not None:
            data = o.data
            self.m.objects.remove(o)
            if data is not None and data.KIND in ("meshes", "lights") and self._users(data) == 0:
                getattr(self.m, data.KIND).remove(data)
                self._made.pop(data.name, None)
        old = self.m.meshes.get(name)
        if old is not None and self._users(old) == 0:
            self.m.meshes.remove(old)
            self._made.pop(name, None)

    def _object(self, name, data, collection, parent):
        o = self.m.objects.new(name, data)
        (collection if collection is not None else self.m.scene.collection).objects.link(o)
        if parent is not None:
            o.parent = parent
        return o

    @staticmethod
    def _active_material(o, names):
        """The scene file's `active_material` of an object whose data has material slots (the first's)."""
        p = o._rec["props"]
        if names and names[0] is not None and "active_material" in p:
            p["active_material"] = {"id_type": "MATERIAL", "name": names[0]}

    def make(self, kind, name, collection=None, parent=None, **kw):
        m = self.m
        if kind == "collection":
            c = m.collections.get(name)
            if c is None:
                c = m.collections.new(name)
                m.scene.collection.children.link(c)
            return c
        if kind == "material":
            from ..core import palette as PAL
            mat = m.materials.get(name) or m.materials.new(name)
            self.principled[mat.name] = {"base_color": (*PAL.linear(kw["color"]), 1.0), "roughness": kw.get("rough", 0.5),
                                         "metallic": kw.get("metal", 0.0), "emission": kw.get("emission"),
                                         "emission_strength": kw.get("strength", 0.0)}
            return mat
        if kind == "marker":
            mk = m.scene.timeline_markers.new(name, frame=int(kw["frame"]))
            if kw.get("camera") is not None:
                mk.camera = kw["camera"]
            return mk
        if kind == "action":
            owner = kw.get("owner")
            return self._action(owner, name) if owner is not None else m.actions.new(name)
        if kind == "strip":
            owner = kw["owner"]
            ad = owner.animation_data or owner.animation_data_create()
            track = kw.get("track")
            tr = ad.nla_tracks.get(track) if track else None
            if tr is None:
                tr = ad.nla_tracks.new()
                if track:
                    tr.name = track
            return tr.strips.new(kw["action"].name, int(kw["start"]), kw["action"])
        if kind == "mesh":
            if "mesh" not in kw:
                data = kw.get("data") or m.meshes.new(name)
                return self._object(name, data, collection, parent)
            self._purge(name)
            mesh = kw["mesh"]
            me = m.meshes.new(name)
            me._rec["vertices"] = int(len(mesh.V))
            self._made[me.name] = mesh
            roles = np.unique(np.concatenate([mesh.Qm, mesh.Tm]).astype(np.int64))
            mats = kw.get("materials")
            self._mat_names[me.name] = [getattr(mats(int(r)), "name", None) for r in roles] if mats else []
            o = self._object(name, me, collection, parent)
            self._active_material(o, self._mat_names[me.name])
            o.location = tuple(kw.get("location", (0.0, 0.0, 0.0)))
            o.rotation_euler = tuple(math.radians(a) for a in kw.get("rotation", (0.0, 0.0, 0.0)))
            return o
        if kind in ("empty", "curve", "camera", "light"):
            self._purge(name)
            if kind == "empty":
                data = None
            elif kind == "curve":
                old = m.curves.get(name)
                if old is not None and self._users(old) == 0:
                    m.curves.remove(old)
                data = m.curves.new(name, "CURVE")
                for typ, pts in kw.get("splines", ()):
                    pts = np.asarray(pts, np.float64)
                    sp = data.splines.new(typ)
                    sp.points.add(len(pts) - 1)
                    sp.points.foreach_set("co", pts.astype(np.float32).ravel())
                self._mat_names[data.name] = [x.name for x in kw.get("materials", ())]
            elif kind == "camera":
                data = m.cameras.new(name)
            else:
                data = m.lights.new(name, kw.get("light_type", "POINT"))
            o = self._object(name, data, collection, parent)
            if kind == "curve":
                self._active_material(o, self._mat_names[data.name])
            return o
        raise NotModelled(f"sc.make({kind!r})", "not in the native backend (materials' nodes, fonts, node groups)")

    def remove(self, thing):
        m = self.m
        if isinstance(thing, str):
            for coll in (m.objects, m.collections, m.actions, m.meshes, m.curves, m.materials):
                if thing in coll:
                    return self.remove(coll[thing])
            return None
        kind = getattr(thing, "KIND", None)
        if kind == "objects":
            data = thing.data
            m.objects.remove(thing)
            if data is not None and self._users(data) == 0 and data.KIND in ("meshes", "curves", "lights",
                                                                              "cameras", "armatures"):
                getattr(m, data.KIND).remove(data)
                self._made.pop(data.name, None)
            return None
        if kind is not None:
            getattr(m, kind).remove(thing)
            return None
        # a marker
        m.scene.timeline_markers.remove(thing)

    def part(self, kind, name, build, *args, table=None, files=(), palette=None, makers=(), **kw):
        """The part `parts.folder(<cache>)/<kind>_<name>/` merged into the scene (`mkmmd.native.parts.merge`:
        Blender's append names) when it is fresh for `table`, `files`, `palette` and the scene's clock; returns what
        its maker returned (`returns`, decoded to this scene's handles). A set's and a model's root is placed from the
        table (`at`, `yaw`, `parent`), as their makers place it; a prop's by the stage after. A part missing, stale or
        without `returns` is made by the build's part maker (`ctx.part_maker.make`: Blender, once); without one
        (the one-stage form, tests) it is refused, naming it."""
        from . import parts as P
        folder = self._part_folder(kind, name)
        s = self.m.scene
        clock = {"frame_start": s.frame_start, "frame_end": s.frame_end, "fps": s.render.fps,
                 "fps_base": s.render.fps_base, "frame0": float(s["mk_frame0"]) if "mk_frame0" in s else None}
        meta, why = None, None
        meta_path = os.path.join(folder, "part.json")
        if not os.path.exists(meta_path):
            why = f"no part at {folder}"
        else:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if "returns" not in meta:
                why = "the part has no `returns` (made before part_dump.make)"
            elif not P.fresh(meta, table or {}, files, palette, clock, meta.get("versions"), memo=self._code_memo,
                             parts_dir=os.path.dirname(folder)):
                why = "the part is stale"
        if why is not None:
            maker = getattr(self.ctx, "part_maker", None)
            if maker is None:
                raise NotModelled(f"sc.part({kind!r}, {name!r})", f"{why}: Blender makes it (no part maker here)")
            meta = maker.make(kind, name, build, args, kw, table=table, files=files, palette=palette,
                              makers=makers, folder=folder, sc=self)
        placement = None
        if kind in ("set", "model") and table is not None:
            placement = {"location": list(table.get("at", (0.0, 0.0, 0.0))), "rotation_mode": "XYZ",
                         "rotation_euler": [0.0, 0.0, math.radians(float(table.get("yaw", 0.0)))],
                         "parent": table.get("parent")}
        m = self.m
        self.sync._doc()                                  # the model's pending writes into its doc
        scene = P.Scene(m._doc, {k: [m._keys[k]] for k in P.ARRAYS})
        scene, names = P.merge(scene, folder, placement=placement)
        self.merged.append((folder, names))
        from . import partmaker
        self.part_origin.update(partmaker.origins(meta, names, kind, name))
        obn = names.get("objects", {})
        for obj, rel in (meta.get("meshes") or {}).items():
            self.mesh_dirs[obn.get(obj, obj)] = os.path.join(folder, rel)
        m.absorb_keys({k: scene.array(k) for k in P.ARRAYS})
        m.reindex()
        return P.decode(meta["returns"], lambda coll, n: self._datablock(coll, n), names)

    def _part_folder(self, kind, name):
        if self.parts_dir is not None:
            base = self.parts_dir
        elif self.ctx is not None:
            from . import parts as P
            base = P.folder(self.ctx.cache)
        else:
            raise NotModelled("sc.part", "no part cache: Scene(parts_dir=...) or a build context")
        return os.path.join(base, f"{kind}_{name}")

    def _datablock(self, coll, n):
        return getattr(self.m, coll)[n]

    def datablocks(self):
        m = self.m
        out = []
        for k in M.KINDS:
            out.extend(getattr(m, k))
        return out

    def files(self):
        raise NotModelled("sc.files", "images, fonts and libraries are not in the scene file")

    def clear(self):
        """Every object and collection removed, then the meshes, armatures, materials, actions, cameras, lights and
        curves nothing uses (Blender's backend's order)."""
        m = self.m
        for o in list(m.objects):
            m.objects.remove(o)
        for c in list(m.collections):
            m.collections.remove(c)
        used = {(r["type"], r["data"]) for r in m._doc["objects"]}
        acts = set()
        for an in m._doc["anim"]:
            acts.add(an.get("action"))
            stack = [s for t in an["nla_tracks"] for s in t["strips"]]
            while stack:
                st = stack.pop()
                acts.add(st.get("action"))
                stack.extend(st.get("strips", ()))
        for kind, typ in (("meshes", "MESH"), ("armatures", "ARMATURE"), ("cameras", "CAMERA"), ("lights", "LIGHT"),
                          ("curves", "CURVE")):
            coll = getattr(m, kind)
            for d in list(coll):
                if (typ, d.name) not in used:
                    coll.remove(d)
                    self._made.pop(d.name, None)
        for a in list(m.actions):
            if a.name not in acts:
                m.actions.remove(a)
        for mat in list(m.materials):             # (no object is left to use one)
            m.materials.remove(mat)
        self.principled = {}
        self._mat_names = {}

    def bounds(self, ob):
        """`ob`'s evaluated bound box (object space, [8, 3] float32, Blender's corner order) where the scene stands."""
        self.stand()
        r = ob._rec
        f = float(self.frame_current)
        if r["type"] == "CURVE":
            box, refused = self.sync.scene().curves_bounds([ob.name], f)
            if ob.name in refused:
                raise NotModelled(f"sc.bounds({ob.name!r})", refused[ob.name])
            return box[0]
        if r["type"] == "MESH" and (r["data"] in self._made or ob.name in self.mesh_dirs):
            V = self.mesh(ob).vertices
            lo, hi = V.min(0), V.max(0)
            x, y, z = zip(lo, hi)
            return np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32)
        return np.asarray(r["props"]["bound_box"], np.float32).reshape(8, 3)   # as saved (empties, unchanged data)

    def ext(self, name):
        import importlib
        try:
            return importlib.import_module(f"{__package__}.scn_ext_{name}")
        except ModuleNotFoundError:
            raise NotModelled(f"sc.ext({name!r})", f"no native twin mkmmd/native/scn_ext_{name}.py") from None

    def save(self, path, frame=None, compress=True):
        """The scene file (a folder): the model written (`scene.json` as the dump writes it, indent 1), the stage's
        hand-over beside it (`handover/`). `frame`: the scene goes there first (a frame change); `compress` means
        nothing here."""
        if frame is not None:
            self.goto(frame)
        self.stand()
        self.m.write(path, indent=1)
        self.m.path = None


# ------------------------------------------------------------------------------------------------------ helpers
def _is_float(owner, path, index):
    from .model_base import resolve
    try:
        v = resolve(owner, path)
    except Exception:  # noqa: BLE001  (a path the model does not resolve: the dump's null)
        return False
    if hasattr(v, "__len__") and not isinstance(v, str):
        v = list(v)[index]
    return isinstance(v, float)


def _is_strip(owner):
    return type(owner).__name__ == "NlaStrip"


def _data_kind(o):
    t = o._rec["type"]
    return M.DATA_KIND.get(t) if hasattr(M, "DATA_KIND") else None


def _keys_of(fc):
    kp = fc.keyframe_points
    n = len(kp)
    co, hl, hr = (np.empty(2 * n) for _ in range(3))
    it = np.empty(n, np.uint8)
    kp.foreach_get("co", co)
    kp.foreach_get("handle_left", hl)
    kp.foreach_get("handle_right", hr)
    kp.foreach_get("interpolation", it)
    k = scn.Keys(co[0::2], co[1::2], it, hl.reshape(-1, 2), hr.reshape(-1, 2), fc.extrapolation, len(fc.modifiers),
                 fc.mute)
    for attr in ("handle_left_type", "handle_right_type", "easing"):
        a = np.empty(n, np.uint8)
        kp.foreach_get(attr, a)
        setattr(k, attr, a)
    return k


def _triangles(mesh):
    """Loop triangles of a core.shell.Mesh's quads and triangles (polygons: the quads, then the triangles): a quad
    is cut on its 0-2 diagonal, on 1-3 when the 0-2 cut folds it (Blender's flip test)."""
    Q, T, V = mesh.Q.astype(np.int64), mesh.T.astype(np.int64), np.asarray(mesh.V, np.float64)
    nq = len(Q)
    if nq:
        a, b, c, d = (V[Q[:, i]] for i in range(4))
        n1 = np.cross(b - a, c - a)
        n2 = np.cross(c - a, d - a)
        flip = (n1 * n2).sum(1) <= 0.0
        t1 = np.where(flip[:, None], Q[:, [0, 1, 3]], Q[:, [0, 1, 2]])
        t2 = np.where(flip[:, None], Q[:, [1, 2, 3]], Q[:, [0, 2, 3]])
        qt = np.stack([t1, t2], 1).reshape(-1, 3)
        qp = np.repeat(np.arange(nq), 2)
    else:
        qt, qp = np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    tris = np.concatenate([qt, T]).astype(np.int32)
    poly = np.concatenate([qp, nq + np.arange(len(T))]).astype(np.int32)
    return tris, poly


def _polygon_area_centre(V, ls, lt, loops):
    """Each polygon's area (half its Newell normal's length) and centre (its vertices' mean), float32 [P], [P, 3]."""
    P = np.asarray(V, np.float64)[loops]
    nxt = np.arange(len(loops)) + 1
    ends = ls + lt
    nxt[ends - 1] = ls                                      # each polygon's last corner wraps to its first
    Q = np.asarray(V, np.float64)[loops[nxt]]
    n = np.add.reduceat(np.cross(P, Q), ls, axis=0) if len(ls) else np.zeros((0, 3))
    c = np.add.reduceat(P, ls, axis=0) / lt[:, None] if len(ls) else np.zeros((0, 3))
    return (0.5 * np.linalg.norm(n, axis=1)).astype(np.float32), c.astype(np.float32)


def _edges(ls, lt, loops):
    """The polygons' edges [E, 2] int32, each once (smaller vertex first), in the order the corners first meet them."""
    if not len(loops):
        return np.zeros((0, 2), np.int32)
    nxt = np.arange(len(loops)) + 1
    nxt[ls + lt - 1] = ls
    e = np.sort(np.stack([loops, loops[nxt]], 1), axis=1)
    _, first = np.unique(e, axis=0, return_index=True)
    return e[np.sort(first)].astype(np.int32)


def _geometry_from_dump(d):
    """A part's mesh dump (mkmmd/blender/mesh_dump.py, format 2) as scn.Geometry."""
    with open(os.path.join(d, "mesh.json"), encoding="utf-8") as f:
        meta = json.load(f)
    raw = np.memmap(os.path.join(d, "mesh.bin"), np.uint8, "r") if os.path.getsize(os.path.join(d, "mesh.bin")) \
        else np.zeros(0, np.uint8)

    def arr(k):
        a = meta["arrays"][k]
        n = int(np.prod(a["shape"]))
        return np.frombuffer(raw, a["dtype"], n, a["offset"]).reshape(a["shape"]) if n else \
            np.zeros(a["shape"], a["dtype"])

    V = arr("position")
    fo = arr("face_offsets").astype(np.int32)
    loops = arr("corner_vert").astype(np.int32)
    ls, lt = fo[:-1], np.diff(fo).astype(np.int32)
    tri = arr("tri_corners")
    names = list(meta.get("vertex_groups") or [])
    if "deform_offsets" in meta["arrays"]:
        start = arr("deform_offsets").astype(np.int64)
        grp, wt = arr("deform_group").astype(np.int32), arr("deform_weight").astype(np.float32)
    else:
        start, grp, wt = np.zeros(len(V) + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)
    weights = {}
    if names:
        owner = np.repeat(np.arange(len(V)), np.diff(start))
        for gi, n in enumerate(names):
            w = np.zeros(len(V), np.float32)
            sel = grp == gi
            w[owner[sel]] = wt[sel]
            weights[n] = w
    shapes = {}
    if meta.get("shape_keys") and "shape_key_position" in meta["arrays"]:
        Pk = arr("shape_key_position")
        shapes = {n: Pk[i] for i, n in enumerate(meta["shape_keys"])}
    attrs = {a["name"]: a for a in meta.get("attributes", ())}
    uv = {n: arr(attrs[n]["array"]) for n in (meta.get("uv_maps") or []) if n in attrs}
    mi = arr("attr:material_index").astype(np.int32) if "attr:material_index" in meta["arrays"] else \
        np.zeros(len(ls), np.int32)
    area, centre = _polygon_area_centre(V, ls, lt, loops)
    return scn.Geometry(vertices=V, loop_start=ls, loop_total=lt, loops=loops,
                        triangles=loops[tri].astype(np.int32), triangle_polygon=arr("tri_face").astype(np.int32),
                        edges=arr("edge_verts").astype(np.int32), material_index=mi, polygon_area=area,
                        polygon_center=centre, weights=weights, group_names=names, deform=(start, grp, wt),
                        shape_keys=shapes, uv=uv, materials=meta.get("materials") or [])
