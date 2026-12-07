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


class Made:
    """A mesh made here (`make("mesh", mesh=)`, `make("mesh_data")`), kept whole: `V` [V, 3] float32, `loop_total`
    [P], `loops` [L], `material_index` [P], `uv` {name: [L, 2]}, `normals` [L, 3] or None, `smooth`, `attributes`
    {name: (domain, array, type)} (FLOAT [n], FLOAT_VECTOR [n, 3]), `edges` [E, 2] given (loose ones: an edge-only
    mesh), `keys` {block name: [V, 3]} (shape keys written here)."""

    def __init__(self, V, loop_total, loops, material_index=None, uv=None, normals=None, smooth=True,
                 attributes=None, edges=None):
        self.V = np.asarray(V, np.float32).reshape(-1, 3)
        self.loop_total = np.asarray(loop_total, np.int32).ravel()
        self.loops = np.asarray(loops, np.int32).ravel()
        self.material_index = np.zeros(len(self.loop_total), np.int32) if material_index is None else \
            np.asarray(material_index, np.int32).ravel()
        self.uv = dict(uv or {})
        self.normals = None if normals is None else np.asarray(normals, np.float32).reshape(-1, 3)
        self.smooth = bool(smooth)
        self.attributes = {k: _attribute(d, a) for k, (d, a) in (attributes or {}).items()}
        self.edges = np.zeros((0, 2), np.int32) if edges is None else np.asarray(edges, np.int32).reshape(-1, 2)
        self.keys = {}

    @classmethod
    def from_shell(cls, mesh):
        """A core.shell.Mesh as Blender's backend makes it (quads then triangles; slots: the sorted roles)."""
        Q, T = np.asarray(mesh.Q, np.int64), np.asarray(mesh.T, np.int64)
        loops = np.concatenate([Q.ravel(), T.ravel()])
        roles = np.concatenate([mesh.Qm, mesh.Tm]).astype(np.int64)
        uv = {} if mesh.UV is None else {"UVMap": np.asarray(mesh.UV, np.float32)[loops]}
        vn = mesh.vertex_normals() if len(mesh.V) else np.zeros((0, 3))   # Blender's backend sets them as custom
        return cls(mesh.V, np.concatenate([np.full(len(Q), 4), np.full(len(T), 3)]), loops,   # split normals
                   np.searchsorted(np.unique(roles), roles), uv, normals=vn[loops])


class NodeGroup:
    """A node group merged from a part (`sc.part("node_group", ...)`): its tree is the part's capture (lit.json
    `groups`: `interface` rows [in_out, name, identifier, socket type, default]), not in the scene file. The handle
    names it and answers `interface.items_tree` from the capture; anything else is refused (NotModelled)."""

    KIND = "node_groups"
    ID_TYPE = id_type = "NODETREE"

    def __init__(self, name, capture=None):
        self.name = name
        self._cap = capture

    @property
    def interface(self):
        import types
        if self._cap is None:
            raise NotModelled(f"node group {self.name!r}.interface", "no part capture holds this node group")
        items = [types.SimpleNamespace(item_type="SOCKET", in_out=io, name=n, identifier=ident, socket_type=st,
                                       default_value=dv) for io, n, ident, st, dv in self._cap["interface"]]
        return types.SimpleNamespace(items_tree=items)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise NotModelled(f"node group {self.name!r}.{name}", "a node group's graph is its part's capture")

    def __repr__(self):
        return f"bpy.data.node_groups[{self.name!r}]"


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
        self.sync.box_of = self._box_of             # the saved-bounds rules; scn_sync decides when they run
        self.sync.curve_boxes = self._curve_boxes
        self.sync.armature_boxes = self._armature_boxes
        self.sync.texspace = self._texspace
        self.sync.dimensions = _dimensions
        self.sync.matrix_local = _matrix_local       # OBJECT children's stored matrix_local: Blender's bits
        self.sync.node_tree_values = self._node_tree_values   # driven/animated node inputs into `mat.lit`
        model.placer = self.place                   # `ob.matrix_world = M` through the model: Blender's bits
        self.armature_boxes_follow = True           # `_armature_boxes`: visible bones (files with bone visibility)
        self.node_groups = Store()
        model.foreign["NODETREE"] = self.node_groups.get   # `md.node_group` reads give the NodeGroup handles
        self.mesh_dirs = dict(mesh_dirs or {})
        self._made = {}            # mesh datablock name -> the core.shell.Mesh it was made of
        self._geo_cache = {}       # geometry read before (`geometry(cache=True)`)
        self._lit_parts = {}       # material name -> its part's capture record as merged (json): unchanged = not handed
        self._group_caps = {}      # node group name -> its part's capture (lit.json `groups`: interface, graph)
        self.part_origin = {}      # (collection, scene name) -> (kind, part name, name in the part): partmaker
        self._new_fc = set()       # F-curve records `key` made
        self._written_keys = {}    # part mesh name -> {block: [V, 3]} key blocks written here
        self._written_attrs = {}   # part mesh name -> {name: (domain, array, kind)} attributes written here
        self._handed = set()       # ("meshes"|"materials", datablock name) a stage made or changed: handed over
        self._true_flags = {}      # F-curve record id -> (discrete, integer) as Blender set them (key_insert)
        self._keyed_dumps = {}     # part mesh name -> (its written blocks' identity, a dump folder with them): `skin`
        self._boxes_owed = {}      # id(object record) -> (record, frame, scene version, dump): `_box_of`'s skinned boxes
        self._part_inputs = {}     # id(mesh object record) -> its skin inputs when its part was merged (`_skin_inputs`)
        self._curve_mods = {id(r): (r, tuple(r["modifiers"])) for r in model._doc["objects"] if r["type"] == "CURVE"}
        #                          id(curve object record) -> (record, its modifiers when its box was evaluated)
        self._tmp = None           # the folder of those dumps (made on first need, removed at exit)
        ho = os.path.join(model.path, "handover", "meshes") if model.path else None
        self._read_meshes = ho if ho and os.path.isdir(ho) else None   # the read scene's hand-over: key blocks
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
        """Blender's backend updates the view layer before it walks (where the scene stands: what was keyed or
        changed since its last evaluation is evaluated there, `update`), so an object the walk leaves out keeps
        that evaluation, not one of the walk's frames."""
        self.update()
        return self._sample(req, frames, memo, then, scoped)

    def _sample(self, req, frames, memo=None, then=None, scoped=True):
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
        if F and scoped:                           # Blender's scope.only hides every visible object outside what
            keep_in = SY.depends(self.m, req.objects())   # the walk reads: a hidden object is deselected
            for r in self.m._doc["objects"]:
                if r["name"] not in keep_in and not r.get("hide_viewport") and r["props"].get("select"):
                    r["props"]["select"] = False
        if wobs:
            W = got["objects"]
            for i, o in enumerate(wobs):
                if o in d["world"]:
                    world[o] = W[:, i].astype(np.float32)
        for a, bn, mat, head, tail in d["bones"]:
            B = got["bones"][a].astype(np.float32)
            heads = tails = None
            if head or tail:
                heads = B[:, :, :3, 3]
            if tail:                                # Blender's pose_bone.tail: head + y axis × length, float32
                L = np.array([lengths[a][b] for b in names[a]], np.float32)   # (300 of 300 recorded cases)
                tails = heads + B[:, :, :3, 1] * L[None, :, None]
            bones[a] = scn.Bones(names[a], B if mat else None, heads if head else None, tails if tail else None)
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
        walk = None
        if F:                                      # the walk's objects and frames (SpeedKeep's held debts: an object
            walk = (keep_in if scoped else None, fr)   # a keyed hide_viewport hides keeps its last shown frame)
        if then == "last":                         # the walk ended on its last frame inside Blender's scope.only:
            if F:                                  # what it evaluated took that frame's values; leaving the scope,
                self._stand_on(fr[-1])             # the objects outside it changed since their last evaluation are
                self._owe(("exit", SY.depends(self.m, req.objects())), walk)   # evaluated there, the rest keep all
                #                                    (recorded: ~/mk-scratch/native/nativekeep/cases/scope.json)
            return out
        to = keep if then is None else then
        self._stand_on(to)
        # the frame change after a scoped walk ending on that frame: every value again (bed_b/d wire: crayon1's keyed
        # grow), but the keyed-hide objects scope.only put back stay shown (the wings: hide_viewport False, drivers
        # and matrices of the frame) -- inferred from the goldens, not recorded
        back = keep_in if F and scoped and float(fr[-1]) == float(to) else None
        self.sync.owe(self.frame_current, None, walk=walk, put=back)   # stored values follow lazily (`stand`)
        return out

    def _stand_on(self, frame):
        """The frame the scene stands on (the record: the evaluator does not read it, so no change to hand over), and
        Blender's camera switch of a frame change: the scene's camera becomes the camera of the last marker at or
        before the frame that has one (none: it stays)."""
        doc = self.m._doc["scene"]
        doc["frame_current"] = int(frame)
        cam = None
        for mk in doc.get("markers") or ():
            if mk.get("camera") and mk["frame"] <= int(frame) and (cam is None or mk["frame"] >= cam[0]):
                cam = (mk["frame"], mk["camera"])
        if cam is not None:
            doc["camera"] = cam[1]

    def _owe(self, scope=None, walk=None):
        """A frame change happened: owed (scn_sync.Sync.owe: pinned, paid lazily per datablock read). `scope`: None
        (every object), names (a walk that ended inside scope.only), ("update", names) (matrices and bounds);
        `walk`: a sample's (object names or None, frames in order)."""
        self.sync.owe(self.frame_current, scope, walk=walk)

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

    def stand(self, who=None):
        """Every frame change owed written into the stored data (save; a test)."""
        self.sync.stand()

    def _armature_boxes(self, names, f, rs):
        """Armature objects' saved bound boxes on frame `f` ({name: [8, 3] float32}; one evaluator for all):
        `_armature_box` of their VISIBLE pose bones' heads and tails (tail = head + the bone's y axis × its length).
        Recorded (~/mk-scratch/native/nativekeep/cases/armbox*.json): the box follows the pose on every frame
        change and update; a bone with `hide`, or whose bone collections are all hidden, is left out; no visible
        bone: the box is zero. Off (`armature_boxes_follow`) until the scene files carry bones' `hide` and the
        armatures' `collections` (Schema's dumper; the goldens re-dumped)."""
        if not self.armature_boxes_follow:
            return {}
        recs = {r["name"]: r for r in self.m._doc["objects"]}
        # an older scene file has no bone visibility (bones' `hide`, `collections`): its saved boxes stand
        names = [n for n in names if "collections" in self.m.armatures[recs[n]["data"]]._rec]
        if not names:
            return {}
        got = rs.sampler(objects=names, armatures={n: None for n in names}).sample(np.array([float(f)]))
        out = {}
        for i, n in enumerate(names):
            r = recs[n]
            arm = self.m.armatures[r["data"]]._rec
            shown = _visible_bones(arm)
            length = {b["name"]: b["length"] for b in arm["bones"]}
            keep = np.array([pb["name"] in shown for pb in r["pose"]["bones"]], bool)
            if not keep.any():
                out[n] = np.zeros((8, 3), np.float32)
                continue
            L = np.array([length[pb["name"]] for pb in r["pose"]["bones"]], np.float32)[keep]
            B = got["bones"][n][0][keep].astype(np.float32)
            heads = B[:, :3, 3]
            tails = heads + B[:, :3, 1] * L[:, None]
            out[n] = _armature_box(np.concatenate([heads, tails]), got["objects"][0, i])
        return out

    def _box_of(self, r, f, rs):
        """The bound box [8, 3] float32 Blender saves for object record `r` evaluated on frame `f` by the rig scene
        `rs`, or None when its saved box stands (unchanged data, an empty, a curve: `_curve_boxes`): a mesh made here
        and not deformed (its vertices' box), a mesh deformed by an armature, a Mesh Cache or shape keys
        (`rig.Scene.skin`: OWED, `_skinned_boxes` at the save pays the last evaluation's: a stage reads boxes through
        `bounds`). A refusal is recorded in `sync.unsettled` and the saved box stands."""
        if r["type"] == "ARMATURE":
            return self._armature_boxes([r["name"]], f, rs).get(r["name"])
        if r["type"] != "MESH":
            return None
        deformed = any(md["type"] in SY.DEFORMS for md in r["modifiers"]) or \
            self.m.meshes[r["data"]]._rec.get("shape_keys")
        made = self._made.get(r["data"])
        if deformed or made is None:
            d = self._dump_dir(r["name"], r["data"]) if deformed else None
            if d is not None:
                if self._as_merged(r):            # nothing it deforms by changed since its part: the part's box
                    self._boxes_owed.pop(id(r), None)
                    return None
                self._boxes_owed[id(r)] = (r, f, rs, d)
            return None                           # unchanged data: its saved bounds stand
        V = made.V
        lo, hi = (V.min(0), V.max(0)) if len(V) else (np.zeros(3, np.float32),) * 2
        x, y, z = zip(lo, hi)
        return np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32)

    def _skin_inputs(self, r):
        """What a deformed mesh object's evaluated box depends on, as stored: its world matrix, its Armature
        modifiers' armatures (world matrix, pose channels), its shape key blocks (values, settings)."""
        recs = {x["name"]: x for x in self.m._doc["objects"]}
        arms = [recs.get((md["props"].get("object") or {}).get("name")) for md in r["modifiers"]
                if md["type"] == "ARMATURE"]
        key = self.m.meshes[r["data"]]._rec.get("shape_keys")
        keys = [k for k in self.m._doc["shape_keys"] if k["name"] == key] if key else []
        return json.dumps([r["matrix_world"], [(a["matrix_world"], a.get("pose")) for a in arms if a], keys],
                          sort_keys=True)

    def _as_merged(self, r):
        """Whether mesh object `r` (of a merged part) deforms by what it did when its part was made: Blender's saved
        box is then the part's to the bit (bed_a/b/d cast's update after a model's merge, StagesEarly's C7b). The
        first change drops it for good."""
        was = self._part_inputs.get(id(r))
        if was is None:
            return False
        if was == self._skin_inputs(r):
            return True
        del self._part_inputs[id(r)]
        return False

    def _skinned_boxes(self):
        """The skinned boxes owed by `_box_of` (each object's last evaluation: its frame, its scene version), written
        with their dimensions (the stored world matrix, `_dimensions`)."""
        live = {id(r) for r in self.m._doc["objects"]}
        owed, self._boxes_owed = self._boxes_owed, {}
        for k, (r, f, rs, d) in owed.items():
            if k not in live:
                continue
            try:
                box = rs.skin(r["name"], d).bound_box(np.array([float(f)]))[0]
            except rig.RigError as e:
                self.sync.unsettled[("objects", r["name"], "bound_box")] = str(e)
                continue
            p = r["props"]
            p["bound_box"] = [float(c) for c in np.asarray(box).ravel()]
            if "dimensions" in p:
                p["dimensions"] = _dimensions(p["bound_box"], r["matrix_world"])

    def _curve_boxes(self, names, f, rs):
        """Curve objects' saved bound boxes on frame `f` (their bevel meshes', one `rig.Scene.curves_bounds`):
        ({name: [8, 3] float32}, {name: refusal}); a refused one's saved box stands (recorded in `sync.unsettled`).
        Each one evaluated holds its evaluated geometry again (`_dropped_boxes`)."""
        got, refused = rs.curves_bounds(list(names), float(f))
        out = {}
        for n, box in zip(names, got):
            if n in refused:
                self.sync.unsettled[("objects", n, "bound_box")] = refused[n]
            else:
                out[n] = box
                r = self.m.objects[n]._rec
                self._curve_mods[id(r)] = (r, tuple(r["modifiers"]))
        return out, refused

    def _dropped_boxes(self):
        """The saved boxes of curve objects that lost a modifier since their box was evaluated: Blender frees an
        object's evaluated geometry when a modifier is removed, and until a frame change evaluates it again its saved
        box is that of its stored control points (`_stored_curve_box`, read when saved: points written after the
        removal count), with its dimensions (bed_a sim: a cable whose hook gives way to keyed points)."""
        live = {id(r) for r in self.m._doc["objects"]}
        for k, (r, mods) in list(self._curve_mods.items()):
            if k not in live:
                del self._curve_mods[k]
                continue
            if all(any(md is x for x in r["modifiers"]) for md in mods):
                continue
            box = _stored_curve_box(self.m.curves[r["data"]]._rec)
            if box is None:
                continue
            p = r["props"]
            p["bound_box"] = [float(c) for c in box.ravel()]
            if "dimensions" in p:
                p["dimensions"] = _dimensions(p["bound_box"], r["matrix_world"])

    @staticmethod
    def _texspace(cu):
        """A curve's auto texture space (recorded, ~/mk-scratch/native/nativekeep2/texspace.json, 14/14 cases, and
        690/698 golden curves: the 8 left are a stale golden texspace before an evaluation): its control points'
        float32 box widened by 1 on each side, then centre and half extent in float32."""
        p = cu._rec["props"]
        if not p.get("use_auto_texspace", True) or "texspace_location" not in p:
            return
        P = [pt["co"][:3] for s in cu._rec["splines"] for pt in (s.get("points") or s.get("bezier_points") or ())]
        if not P:
            return
        P = np.asarray(P, np.float32)
        lo, hi = P.min(0) - np.float32(1), P.max(0) + np.float32(1)
        p["texspace_location"] = [float(v) for v in ((lo + hi) * np.float32(0.5)).astype(np.float32)]
        p["texspace_size"] = [float(v) for v in ((hi - lo) * np.float32(0.5)).astype(np.float32)]

    def update(self):
        """Blender's `view_layer.update()`: no frame change, but the objects whose animation got keys or curves since
        the last evaluation are evaluated on the frame the scene stands on (values written back: Blender's, recorded
        in ~/mk-scratch/native/nativekeep/cases/scope.json), what depends on them follows (its matrices and its
        drivers' results, not its own animation: recorded through Blender's own verbs, cases/StoredH/tests_rec.py
        there: a child of an object keyed again keeps its keyed hide_render), and the stored matrices and saved
        bounds of the objects written since the last write-back (and their children) follow their stored channels:
        owed (`stand`)."""
        keyed, deps = self.sync.keyed_objects()
        ch = self.m.changes_since(self.sync.stood)
        if ch["all"]:
            names = None
        else:
            names = {n for k, n in ch["records"] if k == "objects"} | keyed | deps
            kids = {}
            for r in self.m._doc["objects"]:
                if r["parent"]:
                    kids.setdefault(r["parent"], []).append(r["name"])
            todo = list(names)
            while todo:
                for c in kids.get(todo.pop(), ()):
                    if c not in names:
                        names.add(c)
                        todo.append(c)
        if keyed:
            self._owe(keyed)
        if deps:
            self._owe(("driven", deps))
        self._owe(scope=("update", names))

    def goto(self, frame):
        self._stand_on(frame)
        self._owe()

    def world(self, ob):
        """The stored `matrix_world` once the frame changes owed are paid: the evaluator's own float32 result (or
        the matrix `place` gave), as Blender's backend copies `ob.matrix_world`: no product recomputed here."""
        self.sync.stand(("objects", ob.name), matrices=True)
        return xf.Matrix(np.asarray(ob._rec["matrix_world"], np.float64).reshape(4, 4).tolist())

    def _read(self, req, frames):
        """`sample` as a read where the scene stands (no frame change owed after it: Blender's backend reads
        `matrix_world` there without one)."""
        debts, hook = self.sync.debts, self.m.before_read
        try:
            return self._sample(req, frames, scoped=False)   # Blender's backend reads there: no scope.only
        finally:
            self.sync.debts, self.m.before_read = debts, hook

    def _parent_of(self, ob):
        """`rig.apply_world`'s parent of `ob` where the scene stands: None, ("OBJECT", its stored world), or
        ("BONE", the armature's stored world, the pose bone's matrix (the evaluator's), length, use_relative_parent,
        matrix_local)."""
        p = ob.parent
        if p is None:
            return None
        self.sync.stand(("objects", p.name), matrices=True)
        Pw = np.asarray(p._rec["matrix_world"], np.float32).reshape(4, 4)
        pt = ob.parent_type
        if pt == "OBJECT":
            return ("OBJECT", Pw)
        if pt == "BONE":
            b = ob.parent_bone
            got = self._read(scn.Request().bones(p, [b], matrix=True), [self.frame_current])
            bone = p.data.bones[b]
            return ("BONE", Pw, got.bones(p).matrix[0, 0], float(bone.length), bool(bone.use_relative_parent),
                    np.array(bone.matrix_local, np.float32))
        raise NotModelled(f"place: a parent of type {pt!r}", "object and bone parents only")

    def place(self, ob, matrix, frame=None):
        """Blender's `matrix_world = M`, bit for bit (`rig.apply_world`, Object's cases): the channels it stores
        (location, the rotation of its mode, scale) and the matrices read after it (matrix_world: M itself until
        the next evaluation; matrix_basis, matrix_local)."""
        keep = self.frame_current
        if frame is not None:
            self.goto(frame)
        self.sync.stand(("objects", ob.name))
        r = ob._rec
        mode = r["rotation_mode"]
        rot = "rotation_quaternion" if mode == "QUATERNION" else "rotation_axis_angle" if mode == "AXIS_ANGLE" \
            else "rotation_euler"
        ch = {n: np.asarray(r[n], np.float64) for n, _ in rig.CHANNELS}
        got = rig.apply_world(np.asarray(matrix, np.float32), ch, mode, parent=self._parent_of(ob),
                              parent_inverse=np.asarray(r["matrix_parent_inverse"], np.float32).reshape(4, 4))
        for n in ("location", rot, "scale"):         # written through the model (a change of the scene)
            setattr(ob, n, [float(v) for v in np.asarray(got["channels"][n], np.float32)])
        p = r.get("props", {})
        r["matrix_world"] = SY._f32list(got["matrix_world"])
        for k in ("matrix_world", "matrix_basis", "matrix_local"):
            if k in p:
                p[k] = SY._f32list(got[k])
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
        if r["type"] == "MESH" and not r["modifiers"] and self.m.meshes[r["data"]]._rec.get("shape_keys") is None \
                and (r["data"] in self._made or self._dump_dir(ob.name, r["data"])):   # nothing deforms it: rest mesh
            V = self.geometry(ob, cache=True).vertices
            return np.broadcast_to(np.asarray(V, np.float32), (len(fr), len(V), 3)).copy()
        d = self._dump_dir(ob.name, r["data"])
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
        d = self.mesh_dirs.get(ob.name) or self._handover_dump(ob.name, name)   # a mesh a stage before made
        if d is None:
            raise NotModelled(f"sc.geometry({ob.name!r})", "no mesh dump for it (Scene(mesh_dirs=...))")
        key = (ob.name, name, d)
        g = self._geo_cache.get(key) if cache else None
        if g is None:
            g = _geometry_from_dump(d)
            if name in self._written_keys:
                g.shape_keys = {**(g.shape_keys or {"Basis": g.vertices}), **self._written_keys[name]}
            elif not g.shape_keys and self._handover_dump(ob.name, name):    # blocks a stage before wrote
                g.shape_keys = _geometry_from_dump(self._handover_dump(ob.name, name)).shape_keys
            g.attributes = {**g.attributes, **{k: (dm, a) for k, (dm, a, _) in self._written_attrs.get(name, {}).items()}}
            self._geo_cache[key] = g
        return g

    def _made_geometry(self, name):
        g = self._geo_cache.get(("made", name))
        if g is not None:
            return g
        made = self._made[name]
        V, lt, loops = made.V, made.loop_total, made.loops
        ls = (np.cumsum(lt) - lt).astype(np.int32)
        T, P = _triangles(V, ls, lt, loops)
        area, centre = _polygon_area_centre(V, ls, lt, loops)
        shapes = {}
        if made.keys:
            shapes = {"Basis": V, **made.keys} if "Basis" not in made.keys else dict(made.keys)
        g = scn.Geometry(vertices=V, loop_start=ls, loop_total=lt, loops=loops, triangles=T, triangle_polygon=P,
                         edges=_edges(ls, lt, loops, made.edges), material_index=made.material_index, polygon_area=area,
                         polygon_center=centre, weights={}, group_names=[],
                         deform=(np.zeros(len(V) + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)),
                         shape_keys=shapes, uv=dict(made.uv),
                         attributes={k: (d, a) for k, (d, a, _) in made.attributes.items()},
                         materials=[getattr(x, "name", None) for x in self.m.meshes[name].materials])
        self._geo_cache[("made", name)] = g
        return g

    def _handover_dump(self, ob_name, data):
        """The read scene's hand-over dump of a mesh object a stage before made (no part dump) or wrote key blocks
        to (the part's dump has none of them), or None."""
        if self._read_meshes is None or (ob_name in self.mesh_dirs and not self.m.meshes[data]._rec.get("shape_keys")):
            return None
        d = os.path.join(self._read_meshes, ob_name)
        return d if os.path.isfile(os.path.join(d, "mesh.json")) else None

    def _dump_dir(self, ob_name, data):
        """The mesh dump `rig.Scene.skin` reads for a mesh object: a mesh made here or a part's with key blocks
        written here (a dump written once per mesh and set of blocks, scn_handover's form), or the read scene's
        hand-over when a stage before made it or wrote its blocks, else its part's (`mesh_dirs`); None without one."""
        made = self._made.get(data)
        keys = made.keys if made is not None else self._written_keys.get(data)
        if made is not None or (keys and ob_name in self.mesh_dirs):
            tag = (id(made), tuple(sorted((k, id(v)) for k, v in (keys or {}).items())))
            got = self._keyed_dumps.get(data)
            if got is None or got[0] != tag:
                if self._tmp is None:
                    import atexit
                    import shutil
                    import tempfile
                    self._tmp = tempfile.mkdtemp(prefix="mk-native-keys-")
                    atexit.register(shutil.rmtree, self._tmp, True)
                from . import scn_handover
                folder = os.path.join(self._tmp, str(len(os.listdir(self._tmp))))
                scn_handover._mesh(self, self.m.objects[ob_name], folder)
                self._keyed_dumps[data] = got = (tag, folder)
            return got[1]
        return self._handover_dump(ob_name, data) or self.mesh_dirs.get(ob_name)

    def shape_key(self, ob, name, co, slider_max=1.0):
        """Key block `name` of `ob`'s mesh at positions `co` [V, 3] (stored float32): "Basis" from the mesh's
        vertices first when it has no keys; slider 0..`slider_max`, value 0. Its positions are handed over."""
        me = ob.data
        V = self.geometry(ob).vertices
        co = np.asarray(co, np.float32).reshape(-1, 3)
        if len(co) != len(V):
            raise ValueError(f"shape_key {name!r} of {ob.name!r}: {len(co)} positions, the mesh has {len(V)}")
        keys = self._keys_of(me.name)
        if me.shape_keys is None:
            ob.shape_key_add(name="Basis", from_mix=False)
            keys.setdefault("Basis", np.asarray(V, np.float32).copy())
        kb = me.shape_keys.key_blocks.get(name)
        if kb is None:
            kb = ob.shape_key_add(name=name, from_mix=False)
        kb.slider_min = 0.0
        kb.slider_max = float(slider_max)
        kb.value = 0.0
        keys[kb.name] = co
        self._handed.add(("meshes", me.name))
        self._geo_cache = {k: v for k, v in self._geo_cache.items() if me.name not in k}
        return kb

    def attribute(self, ob, name, values, domain="POINT", kind="FLOAT"):
        """Attribute `name` of `ob`'s mesh (`kind` FLOAT | FLOAT_VECTOR | FLOAT_COLOR | INT on `domain`; an existing
        one keeps its type): stored float32 (int32 for INT), read back in `geometry(ob).attributes`, handed over."""
        me = ob.data
        a = np.asarray(values)
        old = self._attrs_of(me.name).get(name)
        if old is not None:
            domain, kind = old[0], old[2]
        self._attrs_of(me.name)[name] = (domain, a.astype(np.int32 if kind == "INT" else np.float32), kind)
        self._handed.add(("meshes", me.name))
        self._geo_cache = {k: v for k, v in self._geo_cache.items() if me.name not in k}

    def _keys_of(self, mesh):
        made = self._made.get(mesh)
        return made.keys if made is not None else self._written_keys.setdefault(mesh, {})

    def _attrs_of(self, mesh):
        made = self._made.get(mesh)
        if made is not None:
            return made.attributes
        return self._written_attrs.setdefault(mesh, {})

    def view(self, cam, frames, points, size=None):
        """World points `points` [F, 3] through camera object `cam` on `frames`: [F, 3] float64 (x, y in 0..1 from the
        picture's bottom left for `size` (default the scene's resolution), depth). A perspective camera: a pinhole
        of the camera's lens and sensor (its fit: AUTO the larger side), shifts in units of the larger side, depth
        the distance along the view axis; orthographic: `ortho_scale` across the larger side; a fisheye through
        mkmmd.core.fisheye (depth its distance from the camera, negative past its field). Camera settings keyed on
        the frames are taken there."""
        from ..core import fisheye as FE
        fr = np.asarray(frames, np.float64).ravel()
        pts = np.asarray(points, np.float64).reshape(len(fr), 3)
        r = self.scene.render
        if size is None:
            size = (r.resolution_x, r.resolution_y)
        w, h = float(size[0]), float(size[1])
        aspect = (r.pixel_aspect_y / r.pixel_aspect_x) if hasattr(r, "pixel_aspect_x") else 1.0
        cd = cam.data
        names = ("lens", "shift_x", "shift_y", "ortho_scale", "sensor_width", "sensor_height")
        animated = self.sync.animated()
        req = scn.Request().world(cam)
        got = self._read(req, fr)
        W = got.matrix_world(cam).astype(np.float64)
        slots = [("cameras", cd.name, n, 0) for n in names if ("cameras", cd.name, n, 0) in animated]
        vals = {n: np.full(len(fr), float(getattr(cd, n))) for n in names}
        if slots:
            s = self.sync.sampler(repr(("view", slots)), slots=slots)
            out = s.sample(fr)["slots"]
            for j, (_, _, n, _) in enumerate(slots):
                vals[n] = out[:, j]
        R = W[:, :3, :3] / np.linalg.norm(W[:, :3, :3], axis=1, keepdims=True)    # matrix_world.normalized()
        local = np.einsum("fji,fj->fi", R, pts - W[:, :3, 3])                    # camera axes: x right, y up, -z
        res = np.empty((len(fr), 3))
        if cd.type == "PANO":
            fields = {k: getattr(cd, k) for k in ("type", "panorama_type", "fisheye_lens", "fisheye_fov",
                                                  "sensor_width", "sensor_height", "sensor_fit")}
            fields.update({f"fisheye_polynomial_k{i}": getattr(cd, f"fisheye_polynomial_k{i}") for i in range(5)})
            for f in range(len(fr)):                      # (a lens a frame: its shifts may be keyed)
                fl = FE.from_blender(dict(fields, shift_x=vals["shift_x"][f], shift_y=vals["shift_y"][f]),
                                     (int(w), int(h)))
                uv, d = fl.project(local[f:f + 1])
                res[f] = (uv[0, 0], uv[0, 1], d[0])
            return res
        fit = cd.sensor_fit
        horizontal = fit == "HORIZONTAL" or (fit == "AUTO" and w * aspect >= h)
        if cd.type == "ORTHO":
            span = vals["ortho_scale"]
            x, y, depth = local[:, 0], local[:, 1], -local[:, 2]
        else:
            sensor = vals["sensor_width"] if (fit != "VERTICAL" and (fit == "HORIZONTAL" or fit == "AUTO")) \
                else vals["sensor_height"]
            span = sensor / vals["lens"]
            depth = -local[:, 2]
            x, y = local[:, 0] / depth, local[:, 1] / depth
        if horizontal:
            sw, sh = span, span * (h / (w * aspect))
        else:
            sh, sw = span, span * (w * aspect / h)
        unit = span if fit != "AUTO" else np.maximum(sw, sh)    # shifts in units of the fitted side (AUTO: larger)
        sx, sy = vals["shift_x"] * unit, vals["shift_y"] * unit
        res[:, 0] = (x - sx) / sw + 0.5
        res[:, 1] = (y - sy) / sh + 0.5
        res[:, 2] = depth
        return res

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
                raise NotModelled(f"strip {owner.name!r} curve {path!r}",
                                  "set use_animated_time / use_animated_influence first")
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
            self._new_curve_flags(fc, owner, path, index)
        return fc

    def _new_curve_flags(self, fc, owner, path, index):
        """`fcurves.new` sets neither DISCRETE_VALUES nor INT_VALUES. The scene file says false on a float
        property; on another, null where no segment (keys that differ, the left one not constant) shows them."""
        o = fc._own()
        seg = (o.co[1:, 1] != o.co[:-1, 1]) & (o.ip[:-1] != self.m._codes["interpolation"]["CONSTANT"])
        hook, self.m.before_read = self.m.before_read, None      # the type of a value, not the value: owed
        try:                                                     # write-backs do not change a type
            isf = _is_float(owner, path, index)
        finally:
            self.m.before_read = hook
        fc._rec["discrete"] = fc._rec["integer"] = False if isf or seg.any() else None

    def key_many(self, writes):
        """`key` for many curves (the contract: those `key` calls in order). In one pass when every write is to a
        distinct object curve: the curves made per action at once (`fcurves.new_many`), a merging write's old keys
        outside its range kept (`key`'s merge), all keys written with one handle computation (`write_keys_many`: the
        bits of FCurve.update per curve); otherwise `key` call by call."""
        writes = list(writes)
        seen, fast = set(), True
        for w in writes:
            opt = w[5] if len(w) > 5 else {}
            k = (id(w[0]), w[1], w[2])
            if _is_strip(w[0]) or k in seen:
                fast = False
                break
            seen.add(k)
        if not fast:
            return [self.key(*w[:5], **(w[5] if len(w) > 5 else {})) for w in writes]
        fcs, todo = [None] * len(writes), {}
        for i, w in enumerate(writes):
            act = self._action(w[0])
            fc = act.fcurves.find(w[1], index=w[2])
            if fc is None:
                todo.setdefault(id(act._rec), (act, []))[1].append(i)
            fcs[i] = fc
        for act, idx in todo.values():
            made = act.fcurves.new_many([(writes[i][1], writes[i][2], (writes[i][5] if len(writes[i]) > 5 else {})
                                          .get("group")) for i in idx])
            for i, fc in zip(idx, made):
                fcs[i] = fc
                self._new_fc.add(id(fc._rec))
        batch = []
        for fc, w in zip(fcs, writes):
            opt = w[5] if len(w) > 5 else {}
            interp = opt.get("interp", "BEZIER")
            frames, values = np.asarray(w[3], float).ravel(), np.asarray(w[4], float).ravel()
            if not opt.get("replace", True) and len(fc.keyframe_points):    # `key`'s merge: the old keys outside
                old = np.empty(2 * len(fc.keyframe_points))                  # the new frames' range stay
                fc.keyframe_points.foreach_get("co", old)
                of, ov = old[0::2], old[1::2]
                keep = (of < frames.min() - 1e-6) | (of > frames.max() + 1e-6)
                frames = np.concatenate([of[keep], frames])
                values = np.concatenate([ov[keep], values])
                order = np.argsort(frames, kind="stable")
                frames, values = frames[order], values[order]
            batch.append((fc, frames, values, scn.INTERP[interp], "AUTO_CLAMPED" if interp == "BEZIER" else None))
        self.m.write_keys_many(batch)
        for fc, w in zip(fcs, writes):
            ext = (w[5] if len(w) > 5 else {}).get("extrapolation")
            if ext is not None:
                fc.extrapolation = ext
            if id(fc._rec) in self._new_fc:
                self._new_curve_flags(fc, w[0], w[1], w[2])
        return fcs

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

    def key_columns(self, fcs):
        """(native only, for twins) The keys of the F-curve handles `fcs` as columns (Model's `key_columns`:
        key_start [C+1] u64, key_frame/key_value f32, key_interp u8, ext_start [C] i64 (-1 none), key_ext_f32
        [M, 7], key_ext_u8 [M, 3]) plus per curve `extrapolation`, `auto_smoothing`, `discrete`, `integer`,
        `modifiers`, `sampled`."""
        idx = [fc.index for fc in fcs]
        cols = self.m.key_columns(idx)
        recs = [fc._rec for fc in fcs]
        cols.update(extrapolation=[r["extrapolation"] for r in recs], auto_smoothing=[r["auto_smoothing"] for r in recs],
                    discrete=[r.get("discrete") for r in recs], integer=[r.get("integer") for r in recs],
                    modifiers=[len(r["modifiers"]) for r in recs], sampled=[bool(r.get("sampled")) for r in recs])
        return cols

    def put_columns(self, fcs, cols):
        """(native only) Each curve's keys replaced by its rows of `cols` (the `key_columns` layout; handles as
        given, no update): one keys change a curve, which the evaluator takes without reopening."""
        self.m.put_keys([fc.index for fc in fcs], cols)

    def key_insert(self, owner, path, frame, index=-1):
        """`keyframe_insert`: the stored value of `owner.path` (every index when -1) keyed on `frame` (a key there
        takes the value), BEZIER with AUTO_CLAMPED handles, in the owner's action (a new one `<owner>Action`);
        the curve's DISCRETE/INT flags as keyframe_insert sets them (a boolean or enum both, an integer INT)."""
        from .model_base import resolve
        v = resolve(owner, path)
        multi = hasattr(v, "__len__") and not isinstance(v, str)
        vals = list(v) if multi else [v]
        idxs = range(len(vals)) if (multi and index == -1) else [max(index, 0)]
        ad = owner.animation_data or owner.animation_data_create()
        if ad.action is None:
            ad.action = self.m.actions.new(f"{owner.name}Action")
        act = ad.action
        for i in idxs:
            x = vals[i]
            fc = act.fcurves.find(path, index=i)
            if fc is None:
                fc = act.fcurves.new(path, index=i)
                self._new_fc.add(id(fc._rec))
            self._true_flags[id(fc._rec)] = (True, True) if isinstance(x, (bool, str)) else \
                (False, True) if isinstance(x, int) else (False, False)
            fc._rec["discrete"], fc._rec["integer"] = self._true_flags[id(fc._rec)]
            val = float(x) if not isinstance(x, str) else float(_enum_value(owner, path, x))
            o = fc._own()
            at = np.flatnonzero(np.abs(o.co[:, 0] - float(frame)) < 1e-3) if len(o) else []
            if len(at):
                o.co[at[0], 1] = float(np.float32(val))
                fc.keyframe_points[int(at[0])].co = (float(o.co[at[0], 0]), val)
            else:
                kp = fc.keyframe_points
                kp.add(1)
                k = kp[len(kp) - 1]
                k.co = (float(frame), val)
                k.interpolation = "BEZIER"
                k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
            fc.update()
        return True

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
                (collection if collection is not None else m.scene.collection).children.link(c)
            return c
        if kind == "mesh_data":
            me = m.meshes.new(name)
            V = np.asarray(kw["vertices"], np.float32).reshape(-1, 3)
            me._rec["vertices"] = int(len(V))
            attrs = {k: (d, a) for k, (d, a) in (kw.get("attributes") or {}).items()}
            self._made[me.name] = Made(V, kw.get("loop_total", ()), kw.get("loops", ()), kw.get("material_index"),
                                       normals=kw.get("normals"), smooth=kw.get("smooth", False), attributes=attrs,
                                       edges=kw.get("edges"))
            for mat in kw.get("materials", ()):
                me.materials.append(mat)
            self._handed.add(("meshes", me.name))
            return me
        if kind == "material":
            mat = m.materials.get(name) or m.materials.new(name)
            mat.use_nodes = True
            mat.lit = _made_material(mat.lit, kw["color"], kw.get("rough", 0.5), kw.get("metal", 0.0),
                                     kw.get("emission"), kw.get("strength", 0.0))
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
            self._made[me.name] = Made.from_shell(mesh)
            self._handed.add(("meshes", me.name))
            roles = np.unique(np.concatenate([mesh.Qm, mesh.Tm]).astype(np.int64))
            mats = kw.get("materials")
            for r in roles if mats else ():
                me.materials.append(mats(int(r)))    # the object's DATA slots follow (the model)
            o = self._object(name, me, collection, parent)
            self._active_material(o, [getattr(x, "name", None) for x in me.materials])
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
                for x in kw.get("materials", ()):
                    data.materials.append(x)
            elif kind == "camera":
                data = m.cameras.new(name)
            else:
                data = m.lights.new(name, kw.get("light_type", "POINT"))
            o = self._object(name, data, collection, parent)
            if kind == "curve":
                self._active_material(o, [getattr(x, "name", None) for x in data.materials])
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
                 "fps_base": s.render.fps_base, "frame0": float(s["mk_frame0"]) if "mk_frame0" in s else None,
                 "frame": self.frame_current}
        def stale(folder):
            """(the part's meta or None, why it cannot be used as is or None)."""
            meta_path = os.path.join(folder, "part.json")
            if not os.path.exists(meta_path):
                return None, f"no part at {folder}"
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if "returns" not in meta:
                return meta, "the part has no `returns` (made before part_dump.make)"
            if not P.fresh(meta, table or {}, files, palette, clock, meta.get("versions"), memo=self._code_memo,
                           parts_dir=os.path.dirname(folder)):
                return meta, "the part is stale"
            return meta, None

        meta, why = stale(folder)
        if why is not None and getattr(self.ctx, "probe", None):   # the breathe probe (the other palette): its own
            folder = folder + "~breathe"                            # parts beside the build's, so neither remakes
            meta, why = stale(folder)                               # the other's; a fresh shared one is used as is
        if why is not None:
            maker = getattr(self.ctx, "part_maker", None)
            if maker is None:
                raise NotModelled(f"sc.part({kind!r}, {name!r})", f"{why}: Blender makes it (no part maker here)")
            meta = maker.make(kind, name, build, args, kw, table=table, files=files, palette=palette,
                              makers=makers, folder=folder, sc=self)
        lit_path = os.path.join(folder, "lit.json")
        if os.path.exists(lit_path):              # node groups' captures (their graph and interface): the handles'
            with open(lit_path, encoding="utf-8") as f:
                self._group_caps.update(json.load(f).get("groups") or {})
        if not os.path.isdir(os.path.join(folder, "scene")):   # a data part: its maker's value, nothing to merge
            return P.decode(meta["returns"], lambda coll, n: self._datablock(coll, n), {})
        placement = None
        if kind in ("set", "model") and table is not None:
            placement = {"location": list(table.get("at", (0.0, 0.0, 0.0))), "rotation_mode": "XYZ",
                         "rotation_euler": [0.0, 0.0, math.radians(float(table.get("yaw", 0.0)))],
                         "parent": table.get("parent")}
        m = self.m
        in_step = None                                    # the evaluator opens again after a merge: a patch of the
        #                                                   part (`Sync.merging`, `merged`) does not carry the curves
        #                                                   of its node groups yet, and a sample of one then fails
        self.sync._doc()                                  # the model's pending writes into its doc
        before = {id(r) for r in m._doc["objects"]}
        scene = P.Scene(m._doc, {k: [m._keys[k]] for k in P.ARRAYS})
        scene, names = P.merge(scene, folder, placement=placement)
        self.merged.append((folder, names))
        from . import partmaker
        self.part_origin.update(partmaker.origins(meta, names, kind, name))
        obn = names.get("objects", {})
        matn = names.get("materials", {})
        lit_path = os.path.join(folder, "lit.json")
        if matn and os.path.exists(lit_path):     # each material's capture record: `mat.lit` (a stage edits it in
            with open(lit_path, encoding="utf-8") as f:   # place); the hand-over writes the ones that changed
                caps = json.load(f).get("materials") or {}
            ids = names.get("material_ids", {})   # mmd_tools' material_id renumbered by the merge (cast's append)
            for pn, sn in matn.items():
                if pn in caps and sn in m.materials:
                    if sn in ids and "mmd_material" in caps[pn].get("settings", {}):
                        caps[pn]["settings"]["mmd_material"]["material_id"] = ids[sn]
                    m.materials[sn].lit = caps[pn]
                    self._lit_parts[sn] = json.dumps(caps[pn], sort_keys=True)
        for obj, rel in (meta.get("meshes") or {}).items():
            self.mesh_dirs[obn.get(obj, obj)] = os.path.join(folder, rel)
        m.absorb_keys({k: scene.array(k) for k in P.ARRAYS})
        m.reindex()
        self.sync.merged(in_step)
        self._effects(meta.get("effects") or (), names)   # after the merged records are indexed (their actions)
        for r in m._doc["objects"]:              # its deformed meshes: their inputs as merged (`_as_merged`)
            if id(r) not in before and r["type"] == "MESH" and (
                    any(md["type"] in SY.DEFORMS for md in r["modifiers"]) or m.meshes[r["data"]]._rec.get("shape_keys")):
                self._part_inputs[id(r)] = self._skin_inputs(r)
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

    def _effects(self, effects, names):
        """What a part's maker did to another part's objects (part.json `effects`), applied after the merge: an
        object's animation data (`anim`: the action, by its name after the merge, and its settings), its selection
        (`select`). The owner is named as in its own part (mapped through `part_origin`); `active` (the view
        layer's active object) is not in the scene file."""
        inner = {(c, v[2]): n for (c, n), v in self.part_origin.items()}
        acts = names.get("actions", {})
        for e in effects:
            coll, own = e["owner"]
            ob = self.m.objects[inner.get((coll, own), own)]
            if "anim" in e:
                a = e["anim"]
                ad = ob.animation_data or ob.animation_data_create()
                ad.action = self.m.actions[acts.get(a["action"], a["action"])]
                for k in ("action_extrapolation", "action_blend_type", "action_influence", "use_nla"):
                    if k in a:
                        setattr(ad, k, a[k])
            if "select" in e:
                ob._rec["props"]["select"] = bool(e["select"])

    def _datablock(self, coll, n):
        if coll == "node_groups":                 # not in the scene file: the part's capture holds the tree; the
            g = self.node_groups.get(n)           # handle names it (a modifier's `node_group` refers to it by name)
            if g is None:
                g = self.node_groups._d[n] = NodeGroup(n, self._group_caps.get(n))
            return g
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

    def bounds(self, ob):
        """`ob`'s evaluated bound box (object space, [8, 3] float32, Blender's corner order) where the scene stands.
        A mesh nothing deforms (no modifier, no key) is its rest mesh's box: no frame change paid."""
        r = ob._rec
        static = r["type"] == "MESH" and not r["modifiers"] and not self.m.meshes[r["data"]]._rec.get("shape_keys")
        if not static:
            self.sync.stand(("objects", ob.name))
        f = float(self.frame_current)
        if r["type"] == "CURVE":
            box, refused = self.sync.scene().curves_bounds([ob.name], f)
            if ob.name in refused:
                raise NotModelled(f"sc.bounds({ob.name!r})", refused[ob.name])
            return box[0]
        if r["type"] == "MESH" and (r["data"] in self._made or self._dump_dir(ob.name, r["data"])):
            V = self._mesh_frames(ob, np.array([f]))[0]
            lo, hi = (V.min(0), V.max(0)) if len(V) else (np.zeros(3, np.float32),) * 2
            x, y, z = zip(lo, hi)
            return np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32)
        if static:
            self.sync.stand(("objects", ob.name))
        return np.asarray(r["props"]["bound_box"], np.float32).reshape(8, 3)   # as saved (empties, unchanged data)

    def ext(self, name):
        import importlib
        try:
            return importlib.import_module(f"{__package__}.scn_ext_{name}")
        except ModuleNotFoundError:
            raise NotModelled(f"sc.ext({name!r})", f"no native twin mkmmd/native/scn_ext_{name}.py") from None

    def _bone_matrix_local(self, arm, r, poses):
        """A BONE-parented child's `matrix_local` as Blender's getter reads it: inverse_f32(P) · its stored world, P
        the bone's frame (`rig.parent_matrix_f32`: the armature's stored world, the pose bone's matrix of the STORED
        pose, i.e. of the frame change the sync last paid for the armature (`Sync.posed`; frame_current's: bed_a
        09/10 worse, CAbiKeep's trial), the bone's length, `use_relative_parent`, `matrix_local`). `poses`: {(armature,
        bone): pose matrix} kept for the save."""
        key = (arm["name"], r["parent_bone"])
        bone = next(b for b in self.m.armatures[arm["data"]]._rec["bones"] if b["name"] == r["parent_bone"])
        pose = poses.get(key)
        if pose is None:
            ev, frame = self.sync.posed[arm["name"]]
            got = ev.sample([float(frame)], armatures={arm["name"]: [bone["name"]]})
            pose = poses[key] = got["bones"][arm["name"]][0, 0].astype(np.float32)
        P = rig.parent_matrix_f32(np.asarray(arm["matrix_world"], np.float32).reshape(4, 4), pose, bone["length"],
                                  bone["use_relative_parent"], np.asarray(bone["matrix_local"]).reshape(4, 4))
        return _mul_f32(rig.inverse_f32(P), np.asarray(r["matrix_world"], np.float32).reshape(4, 4))

    def save(self, path, frame=None, compress=True):
        """The scene file (a folder): the model written (`scene.json` as the dump writes it, indent 1), the stage's
        hand-over beside it (`handover/`). `frame`: the scene goes there first (a frame change); `compress` means
        nothing here."""
        if frame is not None:
            self.goto(frame)
        self.stand()
        self._skinned_boxes()
        self._dropped_boxes()
        # an OBJECT child's matrix_local as the dump reads it: Blender's getter on the stored world matrices then
        # (Object's rule; every golden dump bit for bit: bed_b 04/09/10/20, bed_a 05/10); a parentless object's is its
        # stored matrix_world whatever its channels (1086/1086 in the five beds' goldens: flight's `parent = None`); a
        # BONE child's on its armature's stored pose (`_bone_matrix_local`; none paid this stage: as stored)
        recs = {r["name"]: r for r in self.m._doc["objects"]}
        poses = {}
        for r in self.m._doc["objects"]:
            p = r.get("props", {})
            if "matrix_local" not in p:
                continue
            if not r["parent"]:
                p["matrix_local"] = list(r["matrix_world"])
            elif r["parent_type"] == "OBJECT":
                p["matrix_local"] = SY._f32list(_matrix_local(recs[r["parent"]]["matrix_world"], r["matrix_world"]))
            elif r["parent_type"] == "BONE" and r["parent"] in self.sync.posed:
                p["matrix_local"] = SY._f32list(self._bone_matrix_local(recs[r["parent"]], r, poses))
        # a curve made here: its DISCRETE/INT flags as the dump measures them (null where no segment shows them)
        F = self.m._doc["fcurves"]
        kept = []
        for r in F:
            if id(r) in self._true_flags:
                o = self.m._own.get(id(r))
                if o is not None:
                    seg = (o.co[1:, 1] != o.co[:-1, 1]) & (o.ip[:-1] != self.m._codes["interpolation"]["CONSTANT"])
                    if not seg.any():
                        kept.append((r, r["discrete"], r["integer"]))
                        r["discrete"] = r["integer"] = None
        settings = self._material_settings()
        prev = self.m.path                         # the scene file this was read from: its hand-over carries over
        try:
            self.m.write(path, indent=1)
            from . import scn_handover
            scn_handover.write(self, path, prev=prev)
        finally:
            for r, d, i in kept:
                r["discrete"], r["integer"] = d, i
            for r, s in settings:
                r.update(s)
        self.m.path = None

    def _material_settings(self):
        """A material's settings written here (`mat.diffuse_color = ...`) belong to its lit record, not the scene
        file (Blender's dump keeps a material's name, `use_nodes` and ID properties only): moved from the record
        into `mat.lit["settings"]` for the save; returns [(record, moved)] to put back after it. A material with no
        lit record keeps them in the file."""
        mats = {id(mat._rec) for mat in self.m.materials}
        for h in list(self.m._kept):              # in-place array writes into the record, then the record only
            if id(h._rec) in mats and h._arr:
                h._flush()
                object.__setattr__(h, "_arr", None)
        moved = []
        for mat in self.m.materials:
            r, rec = mat._rec, mat.lit
            s = {k: r[k] for k in r if k not in _MATERIAL_FILE}
            if not s or rec is None:
                continue
            mat.lit = dict(rec, settings={**rec["settings"], **{k: v for k, v in s.items() if k in rec["settings"]}})
            for k in s:
                del r[k]
            moved.append((r, s))
        return moved

    def _node_tree_values(self, values):
        """Frame-change values of materials' node inputs, [(material name, node name, input index, value)] (a
        float or a sequence), written into `mat.lit["tree"]` (the record's `nodes[...]["inputs"][index]["value"]`,
        float32 as Blender keeps them). A material with no lit record, or no such node or input, is refused."""
        f32 = lambda x: float(np.float32(x))  # noqa: E731
        done = {}
        for name, node, i, v in values:
            rec = done.get(name)
            if rec is None:
                mat = self.m.materials.get(name)
                if mat is None or mat.lit is None or not mat.lit.get("tree"):
                    raise NotModelled(f"node tree value of material {name!r}", "the material has no lit record")
                done[name] = rec = dict(mat.lit, tree=dict(mat.lit["tree"], nodes=list(mat.lit["tree"]["nodes"])))
                mat.lit = rec
            nodes = rec["tree"]["nodes"]
            k = next((j for j, n in enumerate(nodes) if n["name"] == node), None)
            if k is None or not 0 <= i < len(nodes[k]["inputs"]):
                raise NotModelled(f"node tree value {name!r} nodes[{node!r}].inputs[{i}]", "no such node or input")
            n = nodes[k] = dict(nodes[k], inputs=list(nodes[k]["inputs"]))
            n["inputs"][i] = dict(n["inputs"][i], value=[f32(x) for x in v] if hasattr(v, "__len__") else f32(v))


# ------------------------------------------------------------------------------------------------------ helpers
def _enum_value(owner, path, item):
    """An enum's value as keyed (the item's index in its RNA items)."""
    raise NotModelled(f"key_insert of the enum {path!r} ({item!r})", "an enum's item values are not wired yet")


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


def _triangles(V, ls, lt, loops):
    """Loop triangles as vertex indices [T, 3] and their polygons [T] (`_tri_corners`)."""
    C, P = _tri_corners(V, ls, lt, loops)
    return np.asarray(loops, np.int32)[C].astype(np.int32).reshape(-1, 3), P


def _tri_corners(V, ls, lt, loops):
    """Loop triangles as corner indices [T, 3] and their polygons [T], in polygon order: a triangle as it is; a quad
    cut on its 0-2 diagonal, on 1-3 when the 0-2 cut folds it (Blender's flip test); an n-gon fanned from its first
    corner (Blender fills it by its own polyfill: n-gons other than convex ones may differ)."""
    V = np.asarray(V, np.float64)
    loops = np.asarray(loops, np.int64)
    out, poly = [], []
    tri = np.flatnonzero(lt == 3)
    if len(tri):
        out.append(ls[tri][:, None] + np.arange(3))
        poly.append(tri)
    quad = np.flatnonzero(lt == 4)
    if len(quad):
        Qc = ls[quad][:, None] + np.arange(4)
        a, b, c, d = (V[loops[Qc[:, i]]] for i in range(4))
        flip = (np.cross(b - a, c - a) * np.cross(c - a, d - a)).sum(1) <= 0.0
        t1 = np.where(flip[:, None], Qc[:, [0, 1, 3]], Qc[:, [0, 1, 2]])
        t2 = np.where(flip[:, None], Qc[:, [1, 2, 3]], Qc[:, [0, 2, 3]])
        out.append(np.stack([t1, t2], 1).reshape(-1, 3))
        poly.append(np.repeat(quad, 2))
    for p in np.flatnonzero(lt > 4):
        c = np.arange(ls[p], ls[p] + lt[p])
        out.append(np.stack([np.full(len(c) - 2, c[0]), c[1:-1], c[2:]], 1))
        poly.append(np.full(len(c) - 2, p))
    if not out:
        return np.zeros((0, 3), np.int32), np.zeros(0, np.int32)
    T, P = np.concatenate(out), np.concatenate(poly)
    order = np.argsort(P, kind="stable")
    return T[order].astype(np.int32), P[order].astype(np.int32)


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


def _mul_f32(A, B):
    """Blender's 4x4 float32 product (Object's rule): column j of A·B = (A[:,0]·B[0,j] + A[:,1]·B[1,j]) +
    (A[:,2]·B[2,j] + A[:,3]·B[3,j]), every step rounded to float32. [..., 4, 4]."""
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    t = [A[..., :, k:k + 1] * B[..., k:k + 1, :] for k in range(4)]
    return (t[0] + t[1]) + (t[2] + t[3])


def _stored_curve_box(cu):
    """Curve record `cu`'s box [8, 3] float32 from its stored control points, Blender's when its object holds no
    evaluated geometry (recorded, Blender 5.2: ~/mk-scratch/native/nativekeep/cases/curve_box_after_modifier.py; bed_a
    sim's cable bit for bit): every spline's points each widened by its radius on every axis (a NURBS or poly
    point's weight left out), a Bezier point's handles as they stand. None without a point."""
    P = []
    for s in cu["splines"]:
        for pt in s.get("points") or ():
            c, rad = np.asarray(pt["co"][:3], np.float32), np.float32(pt["radius"])
            P += [c - rad, c + rad]
        for pt in s.get("bezier_points") or ():
            c, rad = np.asarray(pt["co"][:3], np.float32), np.float32(pt["radius"])
            P += [c - rad, c + rad, np.asarray(pt["handle_left"], np.float32), np.asarray(pt["handle_right"], np.float32)]
    if not P:
        return None
    P = np.array(P, np.float32)
    x, y, z = zip(P.min(0), P.max(0))
    return np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32)
_MATERIAL_FILE = frozenset({"name", "use_nodes", "custom", "custom_ranges", "custom_defaults"})
_MADE_MATERIAL = None


def _made_material(rec, colour, rough, metal, emission, strength):
    """`make("material")`'s lit record, as Blender's `library.mesh.material`: a new material's record (`rec` None:
    `scn_material.json`, Blender's capture of a new node material, from the bed_a golden bake's `red_yarn` with the
    new material's `diffuse_color`) or the material's own, its Principled BSDF's Base Color, Roughness, Metallic
    (and Emission Color, Emission Strength with an emission) set as float32."""
    global _MADE_MATERIAL
    import copy
    from ..core import palette as PAL
    if rec is None:
        if _MADE_MATERIAL is None:
            with open(os.path.join(os.path.dirname(__file__), "scn_material.json"), encoding="utf-8") as f:
                _MADE_MATERIAL = json.load(f)
        rec = _MADE_MATERIAL
    rec = copy.deepcopy(rec)
    bsdf = next((n for n in (rec.get("tree") or {}).get("nodes", ()) if n["name"] == "Principled BSDF"), None)
    if bsdf is None:
        raise NotModelled("sc.make('material') on a material with no 'Principled BSDF' node", "Blender fails there too")
    f32 = lambda x: float(np.float32(x))  # noqa: E731
    vals = {"Base Color": [*(f32(c) for c in PAL.linear(colour)), 1.0], "Roughness": f32(rough), "Metallic": f32(metal)}
    if emission:
        vals.update({"Emission Color": [*(f32(c) for c in PAL.linear(emission)), 1.0],
                     "Emission Strength": f32(strength)})
    for s in bsdf["inputs"]:
        if s["name"] in vals:
            s["value"] = vals[s["name"]]
    return rec


def _matrix_local(parent_world, matrix_world):
    """An OBJECT-parented child's `matrix_local` as Blender reads it: inverse_f32(P) · W with Blender's product, P
    and W the stored world matrices at read time (golden bed_b 04_cast: 109 of 109 bit for bit; Object's 450
    recorded cases after a frame change, `matrix_basis =` and update)."""
    P = np.asarray(parent_world, np.float32).reshape(4, 4)
    return _mul_f32(rig.inverse_f32(P), np.asarray(matrix_world, np.float32).reshape(4, 4))


def _dimensions(bound_box, matrix_world):
    """An object's `dimensions` as Blender saves them (12 of 12 recorded armature cases bit for bit, golden dumps):
    its box's far corner minus its near one (float32; a box whose corners are reversed measures negative) times its
    world matrix's column lengths in float32 (each column's squares summed (a0 a0 + a1 a1) + a2 a2, square root)."""
    box = np.asarray(bound_box, np.float32).reshape(8, 3)
    W = np.asarray(matrix_world, np.float32).reshape(4, 4)[:3, :3]
    sq = W * W
    size = np.sqrt((sq[0] + sq[1]) + sq[2]).astype(np.float32)
    return [float(v) for v in ((box[6] - box[0]) * size).astype(np.float32)]


def _visible_bones(arm):
    """The names of an armature record's visible bones: not `hide`, and in no bone collection or in one that is
    effectively visible (recorded: a bone only in hidden collections does not count in the object's box)."""
    colls = arm.get("collections") or ()
    member = {}
    for c in colls:
        for b in c.get("bones", ()):
            member.setdefault(b, []).append(bool(c.get("is_visible_effectively", c.get("is_visible", True))))
    return {b["name"] for b in arm["bones"]
            if not b.get("hide") and (b["name"] not in member or any(member[b["name"]]))}


def _armature_box(heads_tails, matrix_world):
    """An armature object's bound box as Blender saves it (`BKE_armature_min_max`; recorded bit for bit:
    ~/mk-scratch/native/nativekeep/cases/CastH/rec_box.py, 12 posed armatures far from the origin and turned, and a
    production's six):
    its pose bones' heads and tails carried into WORLD space (`mul_v3_m4v3`: `x m00 + y m01 + m02 z + m03`, left to
    right in float32), their box, its low and high corners carried back by the world matrix's 32-bit inverse
    (`_inverse_f32`; `transform_point`: `(((0 + x c0) + y c1) + z c2) + location`, in float32), and the box spanned
    by those two points (so a turned armature's box can be reversed: negative dimensions)."""
    W = np.asarray(matrix_world, np.float32).reshape(4, 4)
    P = np.asarray(heads_tails, np.float32).reshape(-1, 3)
    P = ((P[:, :1] * W[:3, 0] + P[:, 1:2] * W[:3, 1]) + W[:3, 2] * P[:, 2:]) + W[:3, 3]
    Wi = _inverse_f32(W)

    def back(p):
        return (((np.float32(0) + p[0] * Wi[:3, 0]) + p[1] * Wi[:3, 1]) + p[2] * Wi[:3, 2]) + Wi[:3, 3]
    lo, hi = back(P.min(0)), back(P.max(0))
    x, y, z = zip(lo, hi)
    return np.array([(x[i], y[j], z[k]) for i, j, k in _CORNERS], np.float32)


def _inverse_f32(M):
    """A 4x4 float32 matrix's inverse as Blender's `invert_m4_m4` computes it (Eigen's SSE 4x4 inverse), bit for bit:
    mkr-rig's `bone::inverse_f32` (the derivation is there). Each block is four floats, a 2x2 in column order."""
    M = np.asarray(M, np.float32)
    c0, c1, c2, c3 = M[:, 0], M[:, 1], M[:, 2], M[:, 3]

    def pick(a, b, i):
        return np.array([a[i[0]], a[i[1]], b[i[2]], b[i[3]]], np.float32)

    def low(a, b):
        return pick(a, b, (0, 1, 0, 1))

    def high(a, b):
        return pick(b, a, (2, 3, 2, 3))

    def det2(x):
        p = pick(x, x, (3, 3, 1, 1)) * x
        return p - high(p, p)

    a, b, c, d = low(c0, c1), high(c1, c0), low(c2, c3), high(c3, c2)
    ab = pick(a, a, (3, 3, 0, 0)) * b - pick(a, a, (1, 1, 2, 2)) * pick(b, b, (2, 3, 0, 1))
    dc = pick(d, d, (3, 3, 0, 0)) * c - pick(d, d, (1, 1, 2, 2)) * pick(c, c, (2, 3, 0, 1))
    da, db, dcc, dd = det2(a), det2(b), det2(c), det2(d)
    t = pick(dc, dc, (0, 2, 1, 3)) * ab
    t = t + high(t, t)
    t = t + pick(t, t, (1, 0, 0, 0))
    r = np.float32(1) / ((da * dd + db * dcc) - t)[0]
    id_ = d * da[0] - (pick(c, c, (0, 0, 2, 2)) * low(ab, ab) + pick(c, c, (1, 1, 3, 3)) * high(ab, ab))
    ia = a * dd[0] - (pick(b, b, (0, 0, 2, 2)) * low(dc, dc) + pick(b, b, (1, 1, 3, 3)) * high(dc, dc))
    ib = c * db[0] - (d * pick(ab, ab, (3, 0, 3, 0)) - pick(d, d, (1, 0, 3, 2)) * pick(ab, ab, (2, 1, 2, 1)))
    ic = b * dcc[0] - (a * pick(dc, dc, (3, 0, 3, 0)) - pick(a, a, (1, 0, 3, 2)) * pick(dc, dc, (2, 1, 2, 1)))
    rd = np.array([r, -r, -r, r], np.float32)
    ia, ib, ic, id_ = ia * rd, ib * rd, ic * rd, id_ * rd
    return np.stack([pick(ia, ib, (3, 1, 3, 1)), pick(ia, ib, (2, 0, 2, 0)),
                     pick(ic, id_, (3, 1, 3, 1)), pick(ic, id_, (2, 0, 2, 0))], axis=1)


def _attribute(domain, a):
    """A float attribute written to a made mesh: (domain, float32 array, type by its shape: FLOAT [n], FLOAT_VECTOR
    [n, 3])."""
    a = np.asarray(a, np.float32)
    return domain, a, "FLOAT" if a.ndim == 1 else {3: "FLOAT_VECTOR", 2: "FLOAT2", 4: "FLOAT_COLOR"}[a.shape[1]]


def _edges(ls, lt, loops, given=None):
    """The mesh's edges [E, 2] int32: the edges given first, as given (an edge-only mesh's), then the polygons' each
    once (smaller vertex first) not given, in the order the corners first meet them."""
    given = np.zeros((0, 2), np.int32) if given is None else np.asarray(given, np.int32).reshape(-1, 2)
    if not len(loops):
        return given
    poly = _poly_edges(ls, lt, loops)
    if len(given):
        have = {tuple(e) for e in np.sort(given, axis=1).tolist()}
        poly = poly[[tuple(e) not in have for e in poly.tolist()]]
    return np.concatenate([given, poly]).astype(np.int32)


def _poly_edges(ls, lt, loops):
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

    def weights():                                          # read on first access (a backend's lazy fields)
        out = {}
        if names:
            owner = np.repeat(np.arange(len(V)), np.diff(start))
            for gi, n in enumerate(names):
                w = np.zeros(len(V), np.float32)
                sel = grp == gi
                w[owner[sel]] = wt[sel]
                out[n] = w
        return {"weights": out}

    def area_centre():
        area, centre = _polygon_area_centre(V, ls, lt, loops)
        return {"polygon_area": area, "polygon_center": centre}
    shapes = {}
    if meta.get("shape_keys") and "shape_key_position" in meta["arrays"]:
        Pk = arr("shape_key_position")
        shapes = {n: Pk[i] for i, n in enumerate(meta["shape_keys"])}
    attrs = {a["name"]: a for a in meta.get("attributes", ())}
    uv = {n: arr(attrs[n]["array"]) for n in (meta.get("uv_maps") or []) if n in attrs}
    floats = {n: (a["domain"], arr(a["array"])) for n, a in attrs.items()
              if a["data_type"].startswith("FLOAT") and n not in uv and not n.startswith(".")}
    mi = arr("attr:material_index").astype(np.int32) if "attr:material_index" in meta["arrays"] else \
        np.zeros(len(ls), np.int32)
    lazy = {"weights": weights, "polygon_area": area_centre, "polygon_center": area_centre}
    return scn.Geometry(lazy=lazy, vertices=V, loop_start=ls, loop_total=lt, loops=loops,
                        triangles=loops[tri].astype(np.int32), triangle_polygon=arr("tri_face").astype(np.int32),
                        edges=arr("edge_verts").astype(np.int32), material_index=mi, group_names=names,
                        deform=(start, grp, wt), shape_keys=shapes, uv=uv, attributes=floats,
                        materials=meta.get("materials") or [])
