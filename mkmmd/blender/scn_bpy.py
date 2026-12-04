"""Blender's backend of the scene interface (mkmmd.scn): the handles are Blender's own objects (`sc.objects` is
`bpy.data.objects`) and every verb does what the stages did before the port, so a build through it is the build as it
was, to the byte. It stays the reference the native backend is compared with. What the stages only did for Blender's
sake (view-layer updates, scoping a walk, going back to the frame) lives here."""
import contextlib
import math

import bpy
import numpy as np

from .. import scn
from . import scope as SCOPE


class Scene(scn.Scene):
    """`ctx`: the build's context (for the walks' memo: mkmmd.blender.build.walkmemo); None outside a build."""

    def __init__(self, ctx=None):
        self.ctx = ctx
        self._geometry = {}             # object name -> (mesh signature, Geometry): geometry(cache=True)

    # the collections read live (a file loaded in this process replaces bpy.data's)
    objects = property(lambda self: bpy.data.objects)
    armatures = property(lambda self: bpy.data.armatures)
    actions = property(lambda self: bpy.data.actions)
    collections = property(lambda self: bpy.data.collections)
    materials = property(lambda self: bpy.data.materials)
    meshes = property(lambda self: bpy.data.meshes)
    curves = property(lambda self: bpy.data.curves)
    cameras = property(lambda self: bpy.data.cameras)
    lights = property(lambda self: bpy.data.lights)
    node_groups = property(lambda self: bpy.data.node_groups)

    @property
    def scene(self):
        return bpy.context.scene

    # ---------------------------------------------------------------------------------------------- evaluation
    def sample(self, req, frames, memo=None, then=None, scoped=True):
        sc = bpy.context.scene
        keep = sc.frame_current
        flist = [int(f) if float(f).is_integer() else float(f) for f in np.asarray(frames).ravel()]
        F = len(flist)
        obs = bpy.data.objects
        d = req.describe()
        names = {}
        for a, bn, *_ in d["bones"]:
            names[a] = [pb.name for pb in obs[a].pose.bones] if bn is None else bn
        for o, kn in d["shapes"]:
            names[("shapes", o)] = [kb.name for kb in obs[o].data.shape_keys.key_blocks] if kn is None else kn
        reads = [obs[o] for o in req.objects()]
        bpy.context.view_layer.update()       # objects removed since the last update leave holes in its list
        m = key = None
        if memo is not None and self.ctx is not None:
            from .build import walkmemo as WM
            m = WM.of(self.ctx)
            if m is not None:
                key = m.key(memo, reads, (d, flist))
                got = m.get(key)
                if got is not None:
                    sc.frame_set(keep if then is None else flist[-1] if then == "last" else int(then))
                    return scn.Sample.from_arrays(req, names, got)
        world = {o: np.empty((F, 4, 4), np.float32) for o in d["world"]}
        basis = {o: np.empty((F, 4, 4), np.float32) for o in d["basis"]}
        meshes = {}
        bones = {}
        for a, bn, mat, head, tail in d["bones"]:
            pbs = obs[a].pose.bones
            at = np.arange(len(pbs)) if bn is None else np.array([pbs.find(b) for b in bn], np.int64)
            if (at < 0).any():
                bad = [b for b, i in zip(bn, at) if i < 0]
                raise KeyError(f"sample: armature {a!r} has no bones {bad}")
            nb = len(pbs)
            bones[a] = (at, nb, scn.Bones(names[a], np.empty((F, len(at), 4, 4), np.float32) if mat else None,
                                          np.empty((F, len(at), 3), np.float32) if head else None,
                                          np.empty((F, len(at), 3), np.float32) if tail else None),
                        np.empty(16 * nb, np.float32), np.empty(3 * nb, np.float32))
        shapes = {}
        for o, kn in d["shapes"]:
            kbs = obs[o].data.shape_keys.key_blocks
            at = np.array([kbs.find(k) for k in names[("shapes", o)]], np.int64)
            shapes[o] = (at, scn.Shapes(names[("shapes", o)], np.empty((F, len(at)), np.float32)),
                         np.empty(len(kbs), np.float32))
        hidden = {o: np.empty(F, bool) for o in d["hidden"]}
        props = {tuple(k): np.empty(F, np.float64) for k in d["props"]}
        if F:
            with SCOPE.only(reads) if scoped else contextlib.nullcontext():
                for i, f in enumerate(flist):
                    if isinstance(f, int):
                        sc.frame_set(f)
                    else:                                  # between frames: the subframe
                        sc.frame_set(math.floor(f), subframe=f - math.floor(f))
                    dg = bpy.context.evaluated_depsgraph_get()
                    for o, arr in world.items():
                        arr[i] = obs[o].evaluated_get(dg).matrix_world
                    for o, arr in basis.items():
                        arr[i] = obs[o].matrix_basis                    # the original's, as the stages read it
                    for o in d["meshes"]:
                        ev = obs[o].evaluated_get(dg)
                        me = ev.to_mesh()
                        try:
                            if o not in meshes:
                                meshes[o] = np.empty((F, len(me.vertices), 3), np.float32)
                            elif len(me.vertices) != meshes[o].shape[1]:
                                raise ValueError(f"sample: mesh {o!r} has {len(me.vertices)} vertices on frame {f}, "
                                                 f"{meshes[o].shape[1]} before")
                            me.vertices.foreach_get("co", meshes[o][i].ravel())
                        finally:
                            ev.to_mesh_clear()
                    for a, (at, nb, b, buf16, buf3) in bones.items():
                        pose = obs[a].evaluated_get(dg).pose.bones
                        if b.matrix is not None:
                            pose.foreach_get("matrix", buf16)                  # column by column
                            b.matrix[i] = buf16.reshape(nb, 4, 4)[at].transpose(0, 2, 1)
                        if b.head is not None:
                            pose.foreach_get("head", buf3)
                            b.head[i] = buf3.reshape(nb, 3)[at]
                        if b.tail is not None:
                            pose.foreach_get("tail", buf3)
                            b.tail[i] = buf3.reshape(nb, 3)[at]
                    for o, (at, s, buf) in shapes.items():
                        obs[o].data.shape_keys.key_blocks.foreach_get("value", buf)
                        s.value[i] = buf[at]
                    for o, arr in hidden.items():
                        arr[i] = obs[o].evaluated_get(dg).hide_render
                    for (o, p), arr in props.items():
                        arr[i] = obs[o].evaluated_get(dg)[p]
        out = scn.Sample(flist, world, {a: v[2] for a, v in bones.items()}, {o: v[1] for o, v in shapes.items()},
                         hidden, props, basis, meshes)
        if m is not None:
            m.put(key, out.arrays())
        if then == "last":                       # as the walk left it: no frame change after the scope
            if not F:
                sc.frame_set(keep)
        else:
            sc.frame_set(keep if then is None else int(then))
        return out

    def update(self):
        bpy.context.view_layer.update()

    def key_insert(self, owner, path, frame, index=-1):
        return owner.keyframe_insert(path, index=index, frame=frame)

    @property
    def filepath(self):
        return bpy.data.filepath

    @property
    def runtime_dir(self):
        import os
        return os.path.dirname(os.path.realpath(bpy.app.binary_path)) + os.sep

    def datablocks(self):
        for name in dir(bpy.data):
            coll = getattr(bpy.data, name, None)
            if not isinstance(coll, bpy.types.bpy_prop_collection) or name in ("window_managers", "workspaces",
                                                                               "screens"):
                continue
            yield from coll

    def files(self):
        import os
        out = set()
        for coll in (bpy.data.images, bpy.data.fonts, bpy.data.libraries, bpy.data.sounds, bpy.data.movieclips,
                     bpy.data.cache_files, bpy.data.volumes):
            for idb in coll:
                fp = getattr(idb, "filepath", "") or ""
                if not fp or fp == "<builtin>" or getattr(idb, "source", "FILE") in ("GENERATED", "VIEWER"):
                    continue
                out.add(os.path.abspath(bpy.path.abspath(fp, library=idb.library)))
        for idb in self.datablocks():               # what was appended from a .blend keeps where it came from
            ref = getattr(idb, "library_weak_reference", None)
            if ref is not None and ref.filepath:
                out.add(os.path.abspath(bpy.path.abspath(ref.filepath)))
        return out

    def goto(self, frame):
        bpy.context.view_layer.update()
        bpy.context.scene.frame_set(int(frame))

    def world(self, ob):
        return ob.matrix_world.copy()

    def place(self, ob, matrix, frame=None):
        if frame is None:
            ob.matrix_world = matrix
            return
        sc = bpy.context.scene
        keep = sc.frame_current
        if int(frame) != keep:
            sc.frame_set(int(frame))
        bpy.context.view_layer.update()
        ob.matrix_world = matrix
        sc.frame_set(keep)

    def mesh(self, ob, frame=None, tag=False):
        sc = bpy.context.scene
        if tag:
            ob.update_tag()
        keep = sc.frame_current
        if frame is not None:
            sc.frame_set(int(frame))
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            V = np.empty(3 * len(me.vertices), np.float32)
            me.vertices.foreach_get("co", V)
            me.calc_loop_triangles()
            T = np.empty(3 * len(me.loop_triangles), np.int32)
            me.loop_triangles.foreach_get("vertices", T)
            P = np.empty(len(me.loop_triangles), np.int32)
            me.loop_triangles.foreach_get("polygon_index", P)
            ls, lt = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("loop_start", ls)
            me.polygons.foreach_get("loop_total", lt)
            lv = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", lv)
            M = np.array(ev.matrix_world, np.float32)
        finally:
            ev.to_mesh_clear()
        if frame is not None:
            sc.frame_set(keep)
        return scn.Mesh(V.reshape(-1, 3), T.reshape(-1, 3), P, M, keep if frame is None else int(frame),
                        loop_start=ls, loop_total=lt, loops=lv)

    def shape_key(self, ob, name, co, slider_max=1.0):
        if ob.data.shape_keys is None:
            ob.shape_key_add(name="Basis", from_mix=False)
        kb = ob.data.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
        kb.data.foreach_set("co", np.asarray(co, np.float64).ravel())
        kb.slider_min, kb.slider_max = 0.0, slider_max
        kb.value = 0.0
        return kb

    def attribute(self, ob, name, values, domain="POINT", kind="FLOAT"):
        me = ob.data
        a = me.attributes.get(name) or me.attributes.new(name, kind, domain)
        key = {"FLOAT": "value", "FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color", "INT": "value"}[a.data_type]
        a.data.foreach_set(key, np.asarray(values, np.int32 if a.data_type == "INT" else np.float32).ravel())
        return a

    def view(self, cam, frames, points, size=None):
        from . import fisheye as FE
        sc = bpy.context.scene
        keep = sc.frame_current
        P = np.asarray(points, float)
        out = np.empty((len(P), 3))
        for i, f in enumerate(np.asarray(frames).ravel()):
            sc.frame_set(int(f))
            out[i] = tuple(FE.view(sc, cam, P[i].tolist(), size))
        sc.frame_set(keep)
        return out

    def geometry(self, ob, cache=False):
        me = ob.data
        if cache:
            sig = (me.as_pointer(), len(me.vertices), len(me.polygons), len(me.loops),
                   tuple(g.name for g in ob.vertex_groups),
                   len(me.shape_keys.key_blocks) if me.shape_keys is not None else 0)
            got = self._geometry.get(ob.name)
            if got is not None and got[0] == sig:
                return got[1]
            g = self.geometry(ob)
            self._geometry[ob.name] = (sig, g)
            return g
        nv, np_, nl = len(me.vertices), len(me.polygons), len(me.loops)
        V = np.empty(3 * nv, np.float32)
        me.vertices.foreach_get("co", V)
        ls, lt, mi = (np.empty(np_, np.int32) for _ in range(3))
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        me.polygons.foreach_get("material_index", mi)
        ed = np.empty(2 * len(me.edges), np.int32)
        me.edges.foreach_get("vertices", ed)
        area = np.empty(np_, np.float32)
        me.polygons.foreach_get("area", area)
        center = np.empty(3 * np_, np.float32)
        me.polygons.foreach_get("center", center)
        loops = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", loops)
        me.calc_loop_triangles()
        T = np.empty(3 * len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        TP = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", TP)
        def groups():
            names = [g.name for g in ob.vertex_groups]
            start = np.zeros(nv + 1, np.int64)
            grp, wt = [], []
            for v in me.vertices:                     # each vertex's entries in its own order (v.groups)
                gs = v.groups
                start[v.index + 1] = len(gs)
                for e in gs:
                    grp.append(e.group)
                    wt.append(e.weight)
            np.cumsum(start, out=start)
            grp = np.array(grp, np.int32)
            wt = np.array(wt, np.float32)
            weights = {n: np.zeros(nv, np.float32) for n in names}
            if len(grp):
                vi = np.repeat(np.arange(nv), np.diff(start))
                ok = (grp >= 0) & (grp < len(names))
                for k, n in enumerate(names):
                    sel = ok & (grp == k)
                    weights[n][vi[sel]] = wt[sel]
            return {"weights": weights, "deform": (start, grp, wt), "group_names": names}

        def shapes():
            out = {}
            if me.shape_keys is not None:
                for kb in me.shape_keys.key_blocks:
                    a = np.empty(3 * nv, np.float32)
                    kb.data.foreach_get("co", a)
                    out[kb.name] = a.reshape(-1, 3)
            return {"shape_keys": out}

        def attributes():
            attrs = {}
            for a in me.attributes:
                if a.name.startswith(".") or a.data_type not in ("FLOAT", "FLOAT_VECTOR", "FLOAT_COLOR"):
                    continue
                w = {"FLOAT": 1, "FLOAT_VECTOR": 3, "FLOAT_COLOR": 4}[a.data_type]
                arr = np.empty(w * len(a.data), np.float32)
                a.data.foreach_get({"FLOAT": "value", "FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color"}[a.data_type],
                                   arr)
                attrs[a.name] = (a.domain, arr if w == 1 else arr.reshape(-1, w))
            return {"attributes": attrs}

        def uv():
            out = {}
            for layer in me.uv_layers:
                a = np.empty(2 * nl, np.float32)
                layer.data.foreach_get("uv", a)
                out[layer.name] = a.reshape(-1, 2)
            return {"uv": out}

        lazy = {"weights": groups, "deform": groups, "group_names": groups, "shape_keys": shapes,
                "attributes": attributes, "uv": uv}
        return scn.Geometry(lazy=lazy, vertices=V.reshape(-1, 3), loop_start=ls, loop_total=lt, loops=loops,
                            triangles=T.reshape(-1, 3), triangle_polygon=TP, material_index=mi,
                            edges=ed.reshape(-1, 2), polygon_area=area, polygon_center=center.reshape(-1, 3),
                            materials=[m.name if m else None for m in me.materials])

    # ---------------------------------------------------------------------------------------------- animation
    def _action(self, owner, name=None):
        ad = owner.animation_data or owner.animation_data_create()
        if ad.action is None:
            ad.action = bpy.data.actions.new(name or f"{owner.name}_act")
        return ad.action

    def key(self, owner, path, index, frames, values, interp="BEZIER", replace=True, group=None, extrapolation=None):
        if not hasattr(owner, "animation_data") and hasattr(owner, "fcurves"):     # an NLA strip's own curve
            fc = owner.fcurves.find(path, index=index)
            if fc is None:
                raise ValueError(f"key: strip {owner.name!r} has no curve {path!r} (set use_animated_influence first)")
        else:
            act = self._action(owner)
            fc = act.fcurves.find(path, index=index)
            if fc is None:
                fc = act.fcurves.new(path, index=index, action_group=group) if group else \
                    act.fcurves.new(path, index=index)
        frames = np.asarray(frames, float)
        values = np.asarray(values, float)
        if not replace and len(fc.keyframe_points):
            old = np.empty(2 * len(fc.keyframe_points))
            fc.keyframe_points.foreach_get("co", old)
            of, ov = old[0::2], old[1::2]
            keep = (of < frames.min() - 1e-6) | (of > frames.max() + 1e-6)
            frames = np.concatenate([of[keep], frames])
            values = np.concatenate([ov[keep], values])
            order = np.argsort(frames, kind="stable")
            frames, values = frames[order], values[order]
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(frames))
        co = np.empty(2 * len(frames))
        co[0::2], co[1::2] = frames, values
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [scn.INTERP[interp]] * len(frames))
        if interp == "BEZIER":                           # RNA enum: FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4
            fc.keyframe_points.foreach_set("handle_left_type", [4] * len(frames))
            fc.keyframe_points.foreach_set("handle_right_type", [4] * len(frames))
        fc.update()
        if extrapolation is not None:
            fc.extrapolation = extrapolation
        return fc

    @staticmethod
    def _fcurve(owner, path, index):
        if not hasattr(owner, "animation_data") and hasattr(owner, "fcurves"):     # an NLA strip's own curves
            return owner.fcurves.find(path, index=index)
        ad = getattr(owner, "animation_data", None)
        act = ad.action if ad is not None else None
        return act.fcurves.find(path, index=index) if act is not None else None

    def keys(self, owner, path, index=0):
        fc = self._fcurve(owner, path, index)
        if fc is None:
            return None
        kp = fc.keyframe_points
        n = len(kp)
        co, hl, hr = (np.empty(2 * n, np.float32) for _ in range(3))
        it, tl, tr, ea = (np.empty(n, np.int32) for _ in range(4))
        kp.foreach_get("co", co)
        kp.foreach_get("handle_left", hl)
        kp.foreach_get("handle_right", hr)
        kp.foreach_get("interpolation", it)
        kp.foreach_get("handle_left_type", tl)
        kp.foreach_get("handle_right_type", tr)
        kp.foreach_get("easing", ea)
        co = co.astype(np.float64)
        return scn.Keys(co[0::2], co[1::2], it.astype(np.uint8), hl.astype(np.float64).reshape(-1, 2),
                        hr.astype(np.float64).reshape(-1, 2), fc.extrapolation, len(fc.modifiers), fc.mute,
                        tl.astype(np.uint8), tr.astype(np.uint8), ea.astype(np.uint8))

    def put(self, owner, path, index, k):
        fc = self._fcurve(owner, path, index)
        if fc is None:
            raise ValueError(f"put: {owner.name!r} has no curve {path!r}[{index}]")
        kp = fc.keyframe_points
        n = len(k.frame)
        kp.clear()
        kp.add(n)
        co = np.empty(2 * n)
        co[0::2], co[1::2] = k.frame, k.value
        kp.foreach_set("co", co)
        kp.foreach_set("handle_left", np.asarray(k.handle_left, float).ravel())
        kp.foreach_set("handle_right", np.asarray(k.handle_right, float).ravel())
        kp.foreach_set("interpolation", np.asarray(k.interpolation, np.int32))
        kp.foreach_set("handle_left_type", np.asarray(k.handle_left_type, np.int32))
        kp.foreach_set("handle_right_type", np.asarray(k.handle_right_type, np.int32))
        kp.foreach_set("easing", np.asarray(k.easing, np.int32))
        fc.update()
        return fc

    def curve(self, owner, path, index, frames):
        fc = self._fcurve(owner, path, index)
        if fc is None:
            return None
        return np.array([fc.evaluate(float(f)) for f in np.asarray(frames).ravel()], np.float64)

    def drive(self, owner, path, index=None, kind="SCRIPTED", expression="", variables=()):
        fc = owner.driver_add(path, index) if index is not None else owner.driver_add(path)
        d = fc.driver
        d.type = kind
        for name, idb, data_path in variables:
            v = d.variables.new()
            v.name, v.type = name, "SINGLE_PROP"
            t = v.targets[0]
            t.id_type, t.id, t.data_path = _ID_TYPE.get(type(idb).__name__, "OBJECT"), idb, data_path
        if kind == "SCRIPTED":
            d.expression = expression
        return fc

    # ---------------------------------------------------------------------------------------------- things
    def make(self, kind, name, collection=None, parent=None, **kw):
        from .library import shell as SH
        if kind == "collection":
            c = bpy.data.collections.get(name)
            if c is None:
                c = bpy.data.collections.new(name)
                (collection.children if collection is not None else bpy.context.scene.collection.children).link(c)
            return c
        if kind == "material":
            from .library import mesh as LM
            return LM.material(name, kw["color"], rough=kw.get("rough", 0.5), metal=kw.get("metal", 0.0),
                               emission=kw.get("emission"), strength=kw.get("strength", 0.0))
        if kind == "marker":
            mk = bpy.context.scene.timeline_markers.new(name, frame=int(kw["frame"]))
            if kw.get("camera") is not None:
                mk.camera = kw["camera"]
            return mk
        if kind == "strip":
            owner = kw["owner"]
            ad = owner.animation_data or owner.animation_data_create()
            track = kw.get("track")
            tr = (ad.nla_tracks.get(track) if track else None) or ad.nla_tracks.new()
            if track and tr.name != track:
                tr.name = track
            return tr.strips.new(name, int(kw["start"]), kw["action"])
        if kind == "action":
            owner = kw.get("owner")
            return self._action(owner, name) if owner is not None else bpy.data.actions.new(name)
        if kind == "node_group":
            old = bpy.data.node_groups.get(name)
            if old is not None:
                bpy.data.node_groups.remove(old)
            return bpy.data.node_groups.new(name, kw.get("tree_type", "GeometryNodeTree"))
        if kind == "font":
            vf = bpy.data.fonts.load(kw["path"], check_existing=True)
            if vf.packed_file is None:
                vf.pack()
            return vf
        if kind == "node_material":
            if kw.get("replace", True):
                from .library.sets import nightkit as NK
                return NK.new_material(name, kw.get("blended", False))[0]
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            m.node_tree.nodes.clear()
            return m
        if kind == "mesh_data" and kw.get("edges") is not None:    # an edge mesh: vertices, edges, attributes
            V = np.asarray(kw["vertices"], np.float32)
            E = np.asarray(kw["edges"], np.int32)
            me = bpy.data.meshes.new(name)
            me.vertices.add(len(V))
            me.vertices.foreach_set("co", V.ravel())
            me.edges.add(len(E))
            me.edges.foreach_set("vertices", E.ravel())
            for an, (domain, arr) in kw.get("attributes", {}).items():
                arr = np.asarray(arr, np.float32)
                vec = arr.ndim == 2
                me.attributes.new(an, "FLOAT_VECTOR" if vec else "FLOAT", domain).data.foreach_set(
                    "vector" if vec else "value", arr.ravel())
            for m in kw.get("materials", ()):
                me.materials.append(m)
            me.update()
            return me
        if kind == "mesh_data":
            V = np.asarray(kw["vertices"], np.float32)
            lt = np.asarray(kw["loop_total"], np.int32)
            lp = np.asarray(kw["loops"], np.int32)
            me = bpy.data.meshes.new(name)
            me.vertices.add(len(V))
            me.vertices.foreach_set("co", V.ravel())
            me.loops.add(len(lp))
            me.loops.foreach_set("vertex_index", lp)
            me.polygons.add(len(lt))
            me.polygons.foreach_set("loop_start", (np.cumsum(lt) - lt).astype(np.int32))
            me.polygons.foreach_set("loop_total", lt)
            if kw.get("material_index") is not None:
                me.polygons.foreach_set("material_index", np.asarray(kw["material_index"], np.int32))
            me.update(calc_edges=True)
            if kw.get("smooth"):
                me.shade_smooth()
            if kw.get("normals") is not None:
                me.normals_split_custom_set([tuple(n) for n in np.asarray(kw["normals"]).tolist()])
            for an, (domain, arr) in kw.get("attributes", {}).items():
                arr = np.asarray(arr, np.float32)
                vec = arr.ndim == 2
                me.attributes.new(an, "FLOAT_VECTOR" if vec else "FLOAT", domain).data.foreach_set(
                    "vector" if vec else "value", arr.ravel())
            return me
        if kind == "mesh" and "mesh" not in kw:          # an object of a mesh datablock: `data`, or a new empty one
            data = kw.get("data")
            o = bpy.data.objects.new(name, data if data is not None else bpy.data.meshes.new(name))
            if collection is not None:
                collection.objects.link(o)
            if parent is not None:
                o.parent = parent
            return o
        if kind == "mesh":
            return SH.mesh_object(name, kw["mesh"], collection, parent, kw["materials"],
                                  loc=kw.get("location", (0.0, 0.0, 0.0)), rot=kw.get("rotation", (0.0, 0.0, 0.0)))
        SH.purge(name)
        if kind == "empty":
            data = None
        elif kind == "curve":
            old = bpy.data.curves.get(name)
            if old is not None and old.users == 0:
                bpy.data.curves.remove(old)
            data = bpy.data.curves.new(name, "CURVE")
            for typ, pts in kw.get("splines", ()):
                pts = np.asarray(pts, np.float64)
                sp = data.splines.new(typ)
                sp.points.add(len(pts) - 1)
                sp.points.foreach_set("co", pts.astype(np.float32).ravel())
            for m in kw.get("materials", ()):
                data.materials.append(m)
        elif kind == "camera":
            data = bpy.data.cameras.new(name)
        elif kind == "light":
            data = bpy.data.lights.new(name, kw.get("light_type", "POINT"))
        else:
            raise ValueError(f"make: no kind {kind!r}")
        o = bpy.data.objects.new(name, data)
        if collection is not None:
            collection.objects.link(o)
        if parent is not None:
            o.parent = parent
        return o

    def remove(self, thing):
        if isinstance(thing, str):
            o = bpy.data.objects.get(thing)
            if o is None:
                return
            thing = o
        if isinstance(thing, bpy.types.Object):
            from .library import shell as SH
            SH.purge(thing.name)
            return
        if isinstance(thing, bpy.types.TimelineMarker):
            bpy.context.scene.timeline_markers.remove(thing)
            return
        for coll in (bpy.data.collections, bpy.data.materials, bpy.data.actions, bpy.data.meshes, bpy.data.curves,
                     bpy.data.cameras, bpy.data.lights, bpy.data.node_groups):
            if coll.get(thing.name) is thing:
                coll.remove(thing)
                return
        raise ValueError(f"remove: cannot remove {thing!r}")

    def ext(self, name):
        import importlib
        return importlib.import_module("mkmmd.blender.scn_ext_" + name)

    def clear(self):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for c in list(bpy.data.collections):
            bpy.data.collections.remove(c)
        for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials, bpy.data.actions, bpy.data.cameras,
                     bpy.data.lights, bpy.data.curves, bpy.data.images):
            for item in list(coll):
                if item.users == 0:
                    coll.remove(item)

    def bounds(self, ob):
        src = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()) if len(ob.modifiers) else ob
        return np.array([tuple(c) for c in src.bound_box], np.float32)

    def part(self, kind, name, build, *args, **kw):
        from . import part_dump as PD
        if kind in PD.FILE_KINDS:                       # a file part: built into its folder, its record returned
            import os
            from ..native import parts as NP
            key = {k: kw.pop(k) for k in ("table", "files", "palette", "makers") if k in kw}
            cache = getattr(self.ctx, "cache", None) if self.ctx is not None else None
            if cache is None and not os.environ.get("MK_PARTS"):
                raise ValueError(f"part {kind!r}: a file part needs the build's cache (a Scene made with ctx) or MK_PARTS")
            out = os.path.join(NP.folder(cache), f"{kind}_{name}")
            return PD.make(out, kind, name, build, args, kw, **key)
        for k in ("table", "files", "palette", "makers"):     # the part's key (the native backend's), not build's
            kw.pop(k, None)
        if isinstance(build, str):                      # "package.module:function": a Blender-side builder
            import importlib
            mod, _, fn = build.partition(":")
            build = getattr(importlib.import_module(mod), fn)
        return build(*args, **kw)

    def save(self, path, frame=None, compress=True):
        if frame is not None:
            bpy.context.scene.frame_set(int(frame))
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=compress)


_ID_TYPE = {"Object": "OBJECT", "Scene": "SCENE", "Material": "MATERIAL", "Mesh": "MESH", "Key": "KEY",
            "Curve": "CURVE", "Armature": "ARMATURE", "Camera": "CAMERA", "Light": "LIGHT", "World": "WORLD",
            "NodeTree": "NODETREE", "ShaderNodeTree": "NODETREE", "GeometryNodeTree": "NODETREE",
            "Collection": "COLLECTION", "Image": "IMAGE", "Action": "ACTION"}
