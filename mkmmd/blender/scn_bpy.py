"""Blender's backend of the scene interface (mkmmd.scn): the handles are Blender's own objects (`sc.objects` is
`bpy.data.objects`) and every verb does what the stages did before the port, so a build through it is the build as it
was, to the byte. It stays the reference the native backend is compared with. What the stages only did for Blender's
sake (view-layer updates, scoping a walk, going back to the frame) lives here."""
import bpy
import numpy as np

from .. import scn
from . import scope as SCOPE


class Scene(scn.Scene):
    """`ctx`: the build's context (for the walks' memo: mkmmd.blender.build.walkmemo); None outside a build."""

    def __init__(self, ctx=None):
        self.ctx = ctx
        d = bpy.data
        self.objects, self.armatures, self.actions = d.objects, d.armatures, d.actions
        self.collections, self.materials, self.meshes, self.curves = d.collections, d.materials, d.meshes, d.curves
        self.cameras, self.lights, self.node_groups = d.cameras, d.lights, d.node_groups

    @property
    def scene(self):
        return bpy.context.scene

    # ---------------------------------------------------------------------------------------------- evaluation
    def sample(self, req, frames, memo=None, then=None):
        sc = bpy.context.scene
        keep = sc.frame_current
        flist = [int(f) for f in np.asarray(frames).ravel()]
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
                    sc.frame_set(keep if then is None else int(then))
                    return scn.Sample.from_arrays(req, names, got)
        world = {o: np.empty((F, 4, 4), np.float32) for o in d["world"]}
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
            with SCOPE.only(reads):
                for i, f in enumerate(flist):
                    sc.frame_set(f)
                    dg = bpy.context.evaluated_depsgraph_get()
                    for o, arr in world.items():
                        arr[i] = obs[o].evaluated_get(dg).matrix_world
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
                         hidden, props)
        if m is not None:
            m.put(key, out.arrays())
        sc.frame_set(keep if then is None else int(then))
        return out

    def world(self, ob):
        return ob.matrix_world.copy()

    def place(self, ob, matrix):
        ob.matrix_world = matrix

    def mesh(self, ob, frame=None):
        sc = bpy.context.scene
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
            M = np.array(ev.matrix_world, np.float32)
        finally:
            ev.to_mesh_clear()
        if frame is not None:
            sc.frame_set(keep)
        return scn.Mesh(V.reshape(-1, 3), T.reshape(-1, 3), P, M, keep if frame is None else int(frame))

    def geometry(self, ob):
        me = ob.data
        nv, np_, nl = len(me.vertices), len(me.polygons), len(me.loops)
        V = np.empty(3 * nv, np.float32)
        me.vertices.foreach_get("co", V)
        ls, lt, mi = (np.empty(np_, np.int32) for _ in range(3))
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        me.polygons.foreach_get("material_index", mi)
        loops = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", loops)
        me.calc_loop_triangles()
        T = np.empty(3 * len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        TP = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", TP)
        weights = {g.name: np.zeros(nv, np.float32) for g in ob.vertex_groups}
        if weights:
            gi = {g.index: g.name for g in ob.vertex_groups}
            for v in me.vertices:
                for e in v.groups:
                    if e.group in gi:
                        weights[gi[e.group]][v.index] = e.weight
        shapes = {}
        if me.shape_keys is not None:
            for kb in me.shape_keys.key_blocks:
                a = np.empty(3 * nv, np.float32)
                kb.data.foreach_get("co", a)
                shapes[kb.name] = a.reshape(-1, 3)
        uv = {}
        for layer in me.uv_layers:
            a = np.empty(2 * nl, np.float32)
            layer.data.foreach_get("uv", a)
            uv[layer.name] = a.reshape(-1, 2)
        return scn.Geometry(vertices=V.reshape(-1, 3), loop_start=ls, loop_total=lt, loops=loops,
                            triangles=T.reshape(-1, 3), triangle_polygon=TP, material_index=mi, weights=weights,
                            shape_keys=shapes, uv=uv, materials=[m.name if m else None for m in me.materials])

    # ---------------------------------------------------------------------------------------------- animation
    def _action(self, owner, name=None):
        ad = owner.animation_data or owner.animation_data_create()
        if ad.action is None:
            ad.action = bpy.data.actions.new(name or f"{owner.name}_act")
        return ad.action

    def key(self, owner, path, index, frames, values, interp="BEZIER", replace=True, group=None, extrapolation=None):
        act = self._action(owner)
        fc = act.fcurves.find(path, index=index)
        if fc is None:
            fc = act.fcurves.new(path, index=index, action_group=group) if group else act.fcurves.new(path, index=index)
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
        it = np.empty(n, np.int32)
        kp.foreach_get("co", co)
        kp.foreach_get("handle_left", hl)
        kp.foreach_get("handle_right", hr)
        kp.foreach_get("interpolation", it)
        co = co.astype(np.float64)
        return scn.Keys(co[0::2], co[1::2], it.astype(np.uint8), hl.astype(np.float64).reshape(-1, 2),
                        hr.astype(np.float64).reshape(-1, 2), fc.extrapolation, len(fc.modifiers), fc.mute)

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
            from .build import collection as get_collection
            return get_collection(name)
        if kind == "material":
            from .library import mesh as LM
            return LM.material(name, kw["color"], rough=kw.get("rough", 0.5), metal=kw.get("metal", 0.0),
                               emission=kw.get("emission"), strength=kw.get("strength", 0.0))
        if kind == "marker":
            mk = bpy.context.scene.timeline_markers.new(name, frame=int(kw["frame"]))
            if kw.get("camera") is not None:
                mk.camera = kw["camera"]
            return mk
        if kind == "action":
            owner = kw.get("owner")
            return self._action(owner, name) if owner is not None else bpy.data.actions.new(name)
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
                     bpy.data.cameras, bpy.data.lights):
            if coll.get(thing.name) is thing:
                coll.remove(thing)
                return
        raise ValueError(f"remove: cannot remove {thing!r}")

    def part(self, kind, name, build, *args, **kw):
        return build(*args, **kw)

    def save(self, path):
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)


_ID_TYPE = {"Object": "OBJECT", "Scene": "SCENE", "Material": "MATERIAL", "Mesh": "MESH", "Key": "KEY",
            "Curve": "CURVE", "Armature": "ARMATURE", "Camera": "CAMERA", "Light": "LIGHT", "World": "WORLD",
            "NodeTree": "NODETREE", "ShaderNodeTree": "NODETREE", "GeometryNodeTree": "NODETREE",
            "Collection": "COLLECTION", "Image": "IMAGE", "Action": "ACTION"}
