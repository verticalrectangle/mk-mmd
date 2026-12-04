"""The native backend's scene: the scene file's model (docs/native_build.md, "The scene file") held as plain data in
this process, navigated and written by Blender's own names, written back as a scene file the evaluator reads.

    sc = Scene.read(DIR)                # scene.json parsed; the key arrays memory-mapped, never copied unless written
    ob = sc.objects["Rig"]              # bpy.data.objects; ob.pose.bones["arm"].constraints.new("IK") ...
    sc.scene.frame_end = 200            # bpy.context.scene
    sc.write(OUT)                       # scene.json + the key arrays (reflinked when no key changed)

Handles are data: every stored property by its RNA name, checked as Blender checks a write (model_rna.py: the RNA
table `rna_defaults.json` and the recorded rules); a new thing takes Blender's defaults. A computed value (a world
matrix, a posed bone's matrix, an evaluated mesh) is refused with the verb that answers it (`Computed`): the model
never evaluates. The same record is the same handle (`is` holds). See model_objects.py and model_anim.py."""

import bisect
import contextlib
import gc
import json
import os
import shutil
import time

import numpy as np

from . import model_anim
from .model_anim import Action, AnimData, FCurve, Own
from .model_base import Coll, Struct, resolve
from .model_objects import (
    DATA_KIND, ID, Armature, Camera, Collection, Curve, Key, Light, Mesh, Object, SceneID, ShapeKey,
)
from .model_rna import NotModelled, Names, f32, num_in, num_out, order_key, table, unique_in

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
KINDS = {  # bpy.data collection -> (handle class, default name)
    "objects": (Object, "Object"), "meshes": (Mesh, "Mesh"), "armatures": (Armature, "Armature"),
    "curves": (Curve, "Curve"), "cameras": (Camera, "Camera"), "lights": (Light, "Light"),
    "actions": (Action, "Action"), "collections": (Collection, "Collection"), "shape_keys": (Key, "Key"),
}
ID_KIND = {"OBJECT": "objects", "MESH": "meshes", "ARMATURE": "armatures", "CURVE": "curves", "CAMERA": "cameras",
           "LIGHT": "lights", "ACTION": "actions", "COLLECTION": "collections", "KEY": "shape_keys"}
model_anim.ID_CLASS.update({t: KINDS[k][0] for t, k in ID_KIND.items()})
FIXED = {"Object": Object, "Mesh": Mesh, "Armature": Armature, "Curve": Curve, "Camera": Camera, "Light": Light,
         "Action": Action, "Collection": Collection, "Key": Key}


class Foreign:
    """A datablock the scene file names but does not hold (a material, an image, a world): its name and type."""

    __slots__ = ("name", "id_type")

    def __init__(self, raw):
        self.name = raw["name"]
        self.id_type = raw["id_type"]

    def __repr__(self):
        return f"<native {self.id_type} {self.name!r} (not in the scene file)>"

    def __eq__(self, o):
        return isinstance(o, Foreign) and (o.name, o.id_type) == (self.name, self.id_type)

    def __hash__(self):
        return hash((self.name, self.id_type))


class IDs:
    """A `bpy.data` collection: in Blender's order (by name, letters folded to lower case), `[name]`, `[i]`, `get`,
    `in`, `keys`, `new`, `remove`; names unique by Blender's rule."""

    __slots__ = ("_sc", "_kind", "_cls", "_default", "_off", "_by", "_names")

    def __init__(self, sc, kind):
        self._sc = sc
        self._kind = kind
        self._cls, self._default = KINDS[kind]
        self._off = 1 if kind == "collections" else 0  # the scene's own collection is first in the file's list
        self._by = {r["name"]: r for r in self._recs()}
        self._names = None

    def _recs(self):
        L = self._sc._doc[self._kind]
        return L[self._off:] if self._off else L

    def names(self):
        if self._names is None:
            self._names = Names(self._by)
            for n, r in self._by.items():
                self._names.taken[n] = r
        return self._names

    def _h(self, rec):
        return self._sc._handle(rec, self._cls)

    def __len__(self):
        return len(self._sc._doc[self._kind]) - self._off

    def __iter__(self):
        return (self._h(r) for r in self._recs())

    def __getitem__(self, k):
        if isinstance(k, str):
            r = self._by.get(k)
            if r is None:
                raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')
            return self._h(r)
        if isinstance(k, slice):
            return [self._h(r) for r in self._recs()[k]]
        return self._h(self._recs()[k])

    def get(self, k, default=None):
        r = self._by.get(k)
        return default if r is None else self._h(r)

    def __contains__(self, k):
        if isinstance(k, str):
            return k in self._by
        return isinstance(k, Struct) and self._by.get(getattr(k, "name", None)) is k._rec

    def keys(self):
        return [r["name"] for r in self._recs()]

    def values(self):
        return list(self)

    def items(self):
        return [(r["name"], self._h(r)) for r in self._recs()]

    def find(self, k):
        for i, r in enumerate(self._recs()):
            if r["name"] == k:
                return i
        return -1

    def foreach_get(self, *a):
        raise NotModelled(f"bpy.data.{self._kind}.foreach_get")

    # making and removing
    def _add(self, rec, name):
        rec["name"] = self.names().unique(name, self._default)
        if isinstance(rec.get("props"), dict) and "name" in rec["props"]:
            rec["props"]["name"] = rec["name"]
        self._insert(rec)
        return self._h(rec)

    def _insert(self, rec):
        L = self._sc._doc[self._kind]
        i = bisect.bisect_right(L, order_key(rec["name"]), lo=self._off, key=lambda r: order_key(r["name"]))
        L.insert(i, rec)
        self._by[rec["name"]] = rec
        self.names().add(rec["name"], rec)

    def _take(self, rec):
        L = self._sc._doc[self._kind]
        for i in range(self._off, len(L)):
            if L[i] is rec:
                del L[i]
                break
        del self._by[rec["name"]]
        self.names().drop(rec["name"])

    def new(self, name, *args, **kw):
        return getattr(self._sc, f"_new_{self._kind}")(self, name, *args, **kw)

    def remove(self, h, do_unlink=True, do_id_user=True, do_ui_user=True):
        self._sc._remove(self, h)


class Scene:
    """The model of a scene file. `objects`, `meshes`, `armatures`, `curves`, `cameras`, `lights`, `actions`,
    `collections`, `shape_keys` are `bpy.data`'s; `scene` is the scene datablock (`bpy.context.scene`)."""

    def __init__(self, doc, keys, path=None):
        self._doc = doc
        self._keys = keys
        self.path = path
        self._h = {}
        self._kept = set()
        self._own = {}
        self._fc_index = {}
        self._stacks = {}
        self._bones = {}
        self._stale_targets = set()
        self._codes = {k: dict(v) for k, v in doc["enums"].items()}
        self._names = {k: {c: n for n, c in v.items()} for k, v in self._codes.items()}
        self._ids = {}
        self._children_of = {}
        for r in doc["objects"]:
            if r["parent"] is not None:
                self._children_of.setdefault(r["parent"], []).append(r["name"])
        self._anim = {}
        self._driver_of = {}
        F = doc["fcurves"]
        for a in doc["anim"]:
            o = a["owner"]
            self._anim[(o["collection"], o["name"], o["embedded"])] = a
            for d in a["drivers"]:
                self._driver_of[id(F[d["fcurve"]])] = d

    # --- files ---------------------------------------------------------------------------------------------------
    @classmethod
    def read(cls, path):
        """Reads a scene file folder: `scene.json` parsed (Python's json: the bench's 30 MB in 0.4 s), the key arrays
        memory-mapped read-only (nothing copied)."""
        with open(os.path.join(path, "scene.json"), "rb") as f, _no_gc():
            doc = json.loads(f.read())
        if doc.get("format") != 1:
            raise ValueError(f"{path}: scene file format {doc.get('format')}, the model reads 1")
        keys = {}
        for k in ARRAYS:
            a = doc["arrays"][k]
            shape = tuple(a["shape"])
            if int(np.prod(shape)) == 0:
                keys[k] = np.zeros(shape, a["dtype"])
            else:
                keys[k] = np.memmap(os.path.join(path, a["file"]), a["dtype"], "r", shape=shape)
        return cls(doc, keys, path)

    def write(self, path, indent=None):
        """Writes the scene file to `path` (a folder; not the one read: its arrays are mapped). Curves not written
        keep their keys where they were (the arrays reflinked when no curve changed, else streamed from the maps
        in runs); written curves' keys from their own arrays; the F-curve table in the dump's order. `indent=1`
        writes `scene.json` as the dump does (byte for byte for an unchanged scene, 1.5 s on the bench against
        0.3 s compact: Python's json has no fast path for indented output)."""
        t0 = time.perf_counter()
        if self.path is not None and os.path.realpath(path) == os.path.realpath(self.path):
            raise ValueError(f"{path}: the folder the scene was read from (its arrays are mapped): write elsewhere")
        os.makedirs(path, exist_ok=True)
        for h in list(self._kept):
            h._flush()
        self._resolve_targets()
        doc = self._doc
        in_scene = self._scene_names()
        for r in doc["objects"]:
            r["in_scene"] = r["name"] in in_scene
        F = doc["fcurves"]
        for a in doc["actions"]:
            if not a["use_frame_range"] and any(id(F[i]) in self._own for i in a["fcurves"]):
                a["frame_range"] = [num_out(x) for x in self._key_range(a)]
        order, remap = [], {}

        def add(i):
            if i not in remap:
                remap[i] = len(order)
                order.append(i)

        def strip_walk(s):
            for i in s["fcurves"]:
                add(i)
            for x in s["strips"]:
                strip_walk(x)

        for a in doc["actions"]:
            for i in a["fcurves"]:
                add(i)
        for an in doc["anim"]:
            for t in an["nla_tracks"]:
                for s in t["strips"]:
                    strip_walk(s)
            for d in an["drivers"]:
                add(d["fcurve"])

        def strip_out(s):
            return dict(s, fcurves=[remap[i] for i in s["fcurves"]], strips=[strip_out(x) for x in s["strips"]])

        out = dict(doc)
        out["actions"] = [dict(a, fcurves=[remap[i] for i in a["fcurves"]]) for a in doc["actions"]]
        out["anim"] = [dict(an, nla_tracks=[dict(t, strips=[strip_out(s) for s in t["strips"]])
                                            for t in an["nla_tracks"]],
                            drivers=[dict(d, fcurve=remap[d["fcurve"]]) for d in an["drivers"]])
                       for an in doc["anim"]]
        same = order == list(range(len(F))) and not any(id(F[i]) in self._own for i in order)
        t1 = time.perf_counter()
        if same:
            out["fcurves"] = F
            n, m = self._keys["key_frame"].shape[0], self._keys["key_ext_f32"].shape[0]
            for k in ARRAYS:
                _copy(os.path.join(self.path, doc["arrays"][k]["file"]), os.path.join(path, doc["arrays"][k]["file"]))
        else:
            out["fcurves"], n, m = self._write_keys(path, [F[i] for i in order])
        arrays = {k: dict(v) for k, v in doc["arrays"].items()}
        for k in ("key_frame", "key_value", "key_interp"):
            arrays[k]["shape"] = [n]
        arrays["key_ext_f32"]["shape"] = [m, 7]
        arrays["key_ext_u8"]["shape"] = [m, 3]
        out["arrays"] = arrays
        t2 = time.perf_counter()
        with open(os.path.join(path, "scene.json"), "w", encoding="utf-8") as f, _no_gc():
            if indent is None:  # one string: json.dump's chunked writes take 4 times as long
                f.write(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            else:
                f.write(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=indent))
        t3 = time.perf_counter()
        return {"keys": n, "ext": m, "curves": len(order), "seconds": {"prepare": t1 - t0, "keys": t2 - t1,
                                                                        "json": t3 - t2}}

    def _write_keys(self, path, recs):
        """Streams the key arrays: curves not written in runs straight from the maps (one write a contiguous run),
        written ones from their own arrays."""
        K = self._keys
        files = {k: open(os.path.join(path, self._doc["arrays"][k]["file"]), "wb") for k in ARRAYS}
        out = []
        n = m = 0
        run = [0, 0]  # the pending run of keys [start, end) in the source
        xrun = [0, 0]  # of handle rows

        def flush_keys():
            if run[1] > run[0]:
                for k in ("key_frame", "key_value", "key_interp"):
                    files[k].write(np.ascontiguousarray(K[k][run[0]:run[1]]).data)
            run[0] = run[1] = 0

        def flush_ext():
            if xrun[1] > xrun[0]:
                files["key_ext_f32"].write(np.ascontiguousarray(K["key_ext_f32"][xrun[0]:xrun[1]]).data)
                files["key_ext_u8"].write(np.ascontiguousarray(K["key_ext_u8"][xrun[0]:xrun[1]]).data)
            xrun[0] = xrun[1] = 0

        try:
            for rec in recs:
                o = self._own.get(id(rec))
                if o is None:
                    s, c = rec["keys"]
                    if run[1] != s or run[1] == run[0]:
                        flush_keys()
                        run[0] = s
                    run[1] = s + c
                    e = rec["ext"]
                    if e is not None:
                        if xrun[1] != e or xrun[1] == xrun[0]:
                            flush_ext()
                            xrun[0] = e
                        xrun[1] = e + c
                    out.append(dict(rec, keys=[n, c], ext=None if e is None else m))
                    n += c
                    m += 0 if e is None else c
                    continue
                flush_keys()
                flush_ext()
                c = len(o)
                files["key_frame"].write(o.co[:, 0].astype(np.float32).data)
                files["key_value"].write(o.co[:, 1].astype(np.float32).data)
                files["key_interp"].write(np.ascontiguousarray(o.ip).data)
                x = o.ext()
                if x is not None:
                    files["key_ext_f32"].write(np.ascontiguousarray(x[0]).data)
                    files["key_ext_u8"].write(np.ascontiguousarray(x[1]).data)
                out.append(dict(rec, keys=[n, c], ext=None if x is None else m))
                n += c
                m += 0 if x is None else c
            flush_keys()
            flush_ext()
        finally:
            for f in files.values():
                f.close()
        return out, n, m

    # --- bpy.data ------------------------------------------------------------------------------------------------
    def _coll(self, kind):
        c = self._ids.get(kind)
        if c is None:
            if kind not in KINDS:
                raise NotModelled(f"bpy.data.{kind}", "not in the scene file")
            c = self._ids[kind] = IDs(self, kind)
        return c

    objects = property(lambda self: self._coll("objects"))
    meshes = property(lambda self: self._coll("meshes"))
    armatures = property(lambda self: self._coll("armatures"))
    curves = property(lambda self: self._coll("curves"))
    cameras = property(lambda self: self._coll("cameras"))
    lights = property(lambda self: self._coll("lights"))
    actions = property(lambda self: self._coll("actions"))
    collections = property(lambda self: self._coll("collections"))
    shape_keys = property(lambda self: self._coll("shape_keys"))

    @property
    def scene(self):
        return self._handle(self._doc["scene"], SceneID)

    @property
    def scenes(self):
        return Coll([self.scene])

    @property
    def filepath(self):
        """The .blend the scene file was dumped from."""
        return self._doc.get("file") or ""

    @property
    def fps(self):
        s = self._doc["scene"]
        return s["fps"] / num_in(s["fps_base"])

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise NotModelled(f"bpy.data.{name}", "not in the scene file")

    # --- handles -------------------------------------------------------------------------------------------------
    def _handle(self, rec, cls, *args):
        h = self._h.get(id(rec))
        if h is None or type(h) is not cls:
            h = self._h[id(rec)] = cls(self, rec, *args)
        return h

    def _forget(self, rec):
        h = self._h.pop(id(rec), None)
        if h is not None:
            self._kept.discard(h)
        self._own.pop(id(rec), None)

    def _drop_kept(self, rec):
        h = self._h.get(id(rec))
        if h is not None and h._arr:
            object.__setattr__(h, "_arr", None)
            self._kept.discard(h)

    def _idref(self, raw):
        kind = ID_KIND.get(raw["id_type"])
        if kind is not None:
            h = self._coll(kind).get(raw["name"])
            if h is not None:
                return h
        if raw["id_type"] == "SCENE" and raw["name"] == self._doc["scene"]["name"]:
            return self.scene
        return Foreign(raw)

    def _idref_of(self, v, fixed, what):
        if v is None:
            return None
        cls = FIXED.get(fixed)
        ok = isinstance(v, ID) and (fixed == "ID" or (cls is not None and isinstance(v, cls)))
        if not ok:
            raise TypeError(f"bpy_struct: item.attr = val: {what} expected a {fixed} type, not "
                            f"{type(v).__name__}")
        return {"id_type": v.ID_TYPE, "name": v.name}

    def _collection(self, name):
        master = self._doc["collections"][0]
        if name == master["name"]:
            return self._handle(master, Collection)
        return self.collections[name]

    def _children(self, ob):
        names = self._children_of.get(ob.name, ())
        return sorted((self.objects[n] for n in names), key=lambda o: order_key(o.name))

    def _reparent(self, ob, parent):
        r = ob._rec
        old = r["parent"]
        if old is not None:
            self._children_of[old].remove(r["name"])
        r["parent"] = None if parent is None else parent.name
        r["props"]["parent"] = None if parent is None else {"id_type": "OBJECT", "name": parent.name}
        if parent is not None:
            self._children_of.setdefault(parent.name, []).append(r["name"])

    def _scene_names(self):
        """Names of the objects in the scene (in a collection the scene's collection reaches)."""
        by = {c["name"]: c for c in self._doc["collections"]}
        seen, out = set(), set()
        stack = [self._doc["collections"][0]["name"]]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            c = by[n]
            out.update(c["objects"])
            stack.extend(c["children"])
        return out

    def _scene_objects(self):
        names = self._scene_names()
        return Coll([self._handle(r, Object) for r in self._doc["objects"] if r["name"] in names])

    def _layer_collection(self, name):
        for v in self._doc["view_layers"]:
            v["layer_collections"].setdefault(name, {"exclude": False, "hide_viewport": False, "holdout": False,
                                                     "indirect_only": False})

    def _stack_of(self, rec):
        s = self._stacks.get(id(rec))
        if s is None:
            for o in self._doc["objects"]:
                for L in [o["constraints"], o["modifiers"]] + ([b["constraints"] for b in o["pose"]["bones"]]
                                                               if o.get("pose") else []):
                    for r in L:
                        self._stacks[id(r)] = L
            s = self._stacks[id(rec)]
        return s

    def _bone_index(self, arm):
        x = self._bones.get(id(arm._rec))
        if x is None:
            by, kids = {}, {}
            for b in arm._rec["bones"]:
                by[b["name"]] = b
                if b["parent"] is not None:
                    kids.setdefault(b["parent"], []).append(b["name"])
            x = self._bones[id(arm._rec)] = (by, kids)
        return x

    def _abspath(self, p):
        if p.startswith("//"):
            return os.path.normpath(os.path.join(os.path.dirname(self._doc.get("file") or ""), p[2:]))
        return os.path.abspath(p)

    # --- making things -------------------------------------------------------------------------------------------
    def _new_objects(self, coll, name, object_data):
        if object_data is None:
            kind = "EMPTY"
        else:
            kind = {"meshes": "MESH", "curves": "CURVE", "cameras": "CAMERA", "lights": "LIGHT",
                    "armatures": "ARMATURE"}.get(getattr(object_data, "KIND", None))
            if kind is None:
                raise TypeError(f"BlendData.objects.new(): {object_data!r} is not object data the model holds")
        rec = table().record(f"object/{kind}")
        rec["data"] = None if object_data is None else object_data.name
        rec["props"]["data"] = None if object_data is None else {"id_type": object_data.ID_TYPE,
                                                                 "name": object_data.name}
        rec["parent"] = None
        rec["props"]["parent"] = None
        rec["collections"] = []
        rec["in_scene"] = False
        if kind == "ARMATURE":
            pose = table().record("pose")
            for b in object_data._rec["bones"]:
                pb = table().record("pose_bone")
                pb["name"] = b["name"]
                pose["bones"].append(pb)
            rec["pose"] = pose
        return coll._add(rec, name)

    def _new_meshes(self, coll, name):
        return coll._add(table().record("mesh"), name)

    def _new_cameras(self, coll, name):
        return coll._add(table().record("camera"), name)

    def _new_lights(self, coll, name, type):
        if not table().has(f"light/{type}"):
            raise TypeError(f'BlendData.lights.new(): enum "{type}" not found')
        return coll._add(table().record(f"light/{type}"), name)

    def _new_curves(self, coll, name, type):
        if type != "CURVE":
            raise NotModelled(f"curves.new(type='{type}')", "only CURVE")
        return coll._add(table().record("curve"), name)

    def _new_armatures(self, coll, name):
        return coll._add(table().record("armature"), name)

    def _new_actions(self, coll, name):
        return coll._add(table().record("action"), name)

    def _new_collections(self, coll, name):
        return coll._add(table().record("collection"), name)

    def _new_shape_keys(self, coll, name):
        raise NotModelled("bpy.data.shape_keys.new", "Blender has none: shape_key_add")

    def _new_fcurve(self, rec):
        self._doc["fcurves"].append(rec)
        return len(self._doc["fcurves"]) - 1

    def _shape_key_add(self, ob, name):
        if ob.type not in ("MESH", "CURVE"):
            raise NotModelled(f"Object.shape_key_add on a {ob.type}")
        data = ob.data
        kname = data._rec.get("shape_keys")
        if kname is None:
            rec = table().record("shape_keys")
            rec["user"] = {"id_type": data.ID_TYPE, "name": data.name}
            key = self.shape_keys._add(rec, "Key")
            data._rec["shape_keys"] = key.name
            if isinstance(data._rec.get("props"), dict) and "shape_keys" in data._rec["props"]:
                data._rec["props"]["shape_keys"] = {"id_type": "KEY", "name": key.name}
        else:
            key = self.shape_keys[kname]
        blocks = key._rec["blocks"]
        names = [b["name"] for b in blocks]
        if not blocks:
            b = table().record("key_block_basis")
            b["name"] = unique_in(names, name, "Key")
            b["relative_key"] = b["name"]
            key._rec["reference_key"] = b["name"]
        else:
            b = table().record("key_block")
            b["name"] = unique_in(names, name, "Key")
            b["relative_key"] = key._rec["reference_key"]
            pos = f32(f32(num_in(blocks[-1]["frame"]) / 100.0) + f32(0.1))
            b["frame"] = f32(pos * 100.0)
        blocks.append(b)
        return self._handle(b, ShapeKey, key)

    # --- renaming and removing -----------------------------------------------------------------------------------
    def _rename(self, h, v):
        coll = self._coll(h.KIND)
        rec = h._rec
        old = rec["name"]
        new = coll.names().unique(v, coll._default, owner=rec)
        if new == old:
            return
        coll._take(rec)
        rec["name"] = new
        if isinstance(rec.get("props"), dict) and "name" in rec["props"]:
            rec["props"]["name"] = new
        coll._insert(rec)
        self._refs(h.ID_TYPE, h.KIND, old, new)

    def _remove(self, coll, h):
        rec = h._rec
        if coll._by.get(rec["name"]) is not rec:
            raise ReferenceError(f"{h!r} is not in bpy.data.{coll._kind}")
        if coll._kind in DATA_KIND.values() and coll._kind != "objects":
            users = [o["name"] for o in self._doc["objects"] if o["data"] == rec["name"]
                     and DATA_KIND.get(o["type"]) == coll._kind]
            if users:
                raise NotModelled(f"bpy.data.{coll._kind}.remove('{rec['name']}')",
                                  f"still the data of {users[:5]}: remove those objects first")
        if coll._kind == "objects":
            for c in self._doc["collections"]:
                if rec["name"] in c["objects"]:
                    c["objects"].remove(rec["name"])
            if rec["parent"] is not None:
                self._children_of[rec["parent"]].remove(rec["name"])
            for cn in self._children_of.pop(rec["name"], ()):
                cr = self.objects._by[cn]
                cr["parent"] = None
                cr["props"]["parent"] = None
        self._anim_clear(h)
        coll._take(rec)
        self._refs(h.ID_TYPE, h.KIND, rec["name"], None)
        self._forget(rec)

    def _refs(self, id_type, kind, old, new):
        """Every reference to a renamed (`new`) or removed (`new` None) datablock follows it."""
        doc = self._doc

        def by_name(x):
            return new if x == old else x

        if kind == "objects":
            for o in doc["objects"]:
                o["parent"] = by_name(o["parent"])
                for c in _constraints(o):
                    c["target"] = by_name(c["target"])
            if old in self._children_of:
                self._children_of[new] = self._children_of.pop(old)
            for c in doc["collections"]:
                c["objects"] = [n for n in (by_name(x) for x in c["objects"]) if n is not None]
            s = doc["scene"]
            s["camera"] = by_name(s["camera"])
            for m in s["markers"]:
                m["camera"] = by_name(m["camera"])
        elif kind == "actions":
            for an in doc["anim"]:
                an["action"] = by_name(an["action"])
                for t in an["nla_tracks"]:
                    for st in _strips(t["strips"]):
                        st["action"] = by_name(st["action"])
        elif kind == "shape_keys":
            for m in doc["meshes"] + doc["curves"]:
                m["shape_keys"] = by_name(m["shape_keys"])
        elif kind == "collections":
            for c in doc["collections"]:
                c["children"] = [n for n in (by_name(x) for x in c["children"]) if n is not None]
            for o in doc["objects"]:
                o["collections"] = [n for n in (by_name(x) for x in o["collections"]) if n is not None]
            for v in doc["view_layers"]:
                lc = v["layer_collections"]
                if old in lc:
                    x = lc.pop(old)
                    if new is not None:
                        lc[new] = x
        if kind in DATA_KIND.values():
            for o in doc["objects"]:
                if DATA_KIND.get(o["type"]) == kind and o["data"] == old:
                    o["data"] = new
        a = self._anim.pop((kind, old, None), None)
        if a is not None and new is not None:
            a["owner"]["name"] = new
            self._anim[(kind, new, None)] = a
        roots = [doc["objects"], doc["cameras"], doc["lights"], doc["curves"], doc["shape_keys"], doc["anim"]]
        _walk(roots, id_type, old, new)
        self._fc_index.clear()

    # --- animation data ------------------------------------------------------------------------------------------
    def _anim_of(self, idb):
        a = self._anim.get((idb.KIND, idb.name, None))
        return None if a is None else self._handle(a, AnimData, idb)

    def _anim_create(self, idb):
        h = self._anim_of(idb)
        if h is not None:
            return h
        a = table().record("anim")
        a["owner"] = {"collection": idb.KIND, "name": idb.name, "embedded": None}
        self._doc["anim"].append(a)
        self._anim[(idb.KIND, idb.name, None)] = a
        return self._handle(a, AnimData, idb)

    def _anim_clear(self, idb):
        a = self._anim.pop((idb.KIND, idb.name, None), None)
        if a is None:
            return
        self._doc["anim"].remove(a)
        F = self._doc["fcurves"]
        for d in a["drivers"]:
            self._driver_of.pop(id(F[d["fcurve"]]), None)
        self._forget(a)

    def _driver_add(self, idb, path, index=-1):
        v = resolve(idb, path)
        n = len(v) if hasattr(v, "__len__") and not isinstance(v, str) else 0
        if index == -1 and n:
            return [self._driver_add(idb, path, i) for i in range(n)]
        i = max(int(index), 0)
        x = v[i] if n else v
        ad = self._anim_create(idb)
        for fc in ad.drivers:
            if fc.data_path == path and fc.array_index == i:
                return fc
        d = table().record("driver")
        fr = d.pop("fcurve_record")
        fr["data_path"], fr["array_index"] = path, i
        d["fcurve"] = self._new_fcurve(fr)
        d["expression"] = repr(float(x)) if isinstance(x, float) else repr(x)
        ad._rec["drivers"].append(d)
        self._driver_of[id(fr)] = d
        return self._handle(fr, FCurve)

    def _driver_remove(self, idb, path, index=-1):
        ad = self._anim_of(idb)
        if ad is None:
            return False
        F = self._doc["fcurves"]
        keep, gone = [], False
        for d in ad._rec["drivers"]:
            fc = F[d["fcurve"]]
            if fc["data_path"] == path and (index == -1 or fc["array_index"] == index):
                self._driver_of.pop(id(fc), None)
                self._forget(fc)
                gone = True
            else:
                keep.append(d)
        ad._rec["drivers"][:] = keep
        return gone

    def _driver_remove_fc(self, ad, fc):
        F = self._doc["fcurves"]
        L = ad._rec["drivers"]
        for j, d in enumerate(L):
            if F[d["fcurve"]] is fc._rec:
                del L[j]
                self._driver_of.pop(id(fc._rec), None)
                self._forget(fc._rec)
                return
        raise RuntimeError(f"{fc!r} is not a driver of {ad.id_data!r}")

    def _resolve_targets(self):
        """A changed driver target's single property, resolved on the model as the dump resolves it."""
        if not self._stale_targets:
            return
        for an in self._doc["anim"]:
            for d in an["drivers"]:
                for v in d["variables"]:
                    for t in v["targets"]:
                        if id(t) not in self._stale_targets:
                            continue
                        t["value"] = None
                        if v["type"] == "SINGLE_PROP" and t.get("id") and t.get("data_path"):
                            h = self._idref(t["id"])
                            try:
                                x = resolve(h, t["data_path"])
                            except (AttributeError, KeyError, IndexError, ValueError, TypeError):
                                continue
                            if isinstance(x, (bool, int, str)):
                                t["value"] = x
                            elif isinstance(x, float):
                                t["value"] = num_out(x)
        self._stale_targets.clear()

    def _key_range(self, action_rec):
        F = self._doc["fcurves"]
        K = self._keys
        lo, hi = np.inf, -np.inf
        for i in action_rec["fcurves"]:
            o = self._own.get(id(F[i]))
            if o is not None:
                f = o.co[:, 0]
            else:
                s, n = F[i]["keys"]
                f = K["key_frame"][s:s + n]
            if len(f):
                lo, hi = min(lo, float(f.min())), max(hi, float(f.max()))
        return (0.0, 0.0) if lo > hi else (lo, hi)


def _constraints(o):
    yield from o["constraints"]
    if o.get("pose"):
        for b in o["pose"]["bones"]:
            yield from b["constraints"]


def _strips(strips):
    for s in strips:
        yield s
        yield from _strips(s["strips"])


def _walk(x, id_type, old, new):
    """Replaces every `{"id_type": id_type, "name": old}` under `x` (renamed: its name; removed: None)."""
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, dict):
                if v.get("id_type") == id_type and v.get("name") == old and len(v) <= 3:
                    if new is None:
                        x[k] = None
                    else:
                        v["name"] = new
                else:
                    _walk(v, id_type, old, new)
            elif isinstance(v, list) and v and isinstance(v[0], (dict, list)):
                _walk(v, id_type, old, new)
    elif isinstance(x, list):
        for v in x:
            if isinstance(v, (dict, list)):
                _walk(v, id_type, old, new)


@contextlib.contextmanager
def _no_gc():
    """Python's cycle collector walks the millions of new objects json makes (a fifth of the bench's read): off
    while parsing, which makes no cycles."""
    on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


FICLONE = 0x40049409  # linux/fs.h: _IOW(0x94, 9, int)


def _copy(src, dst):
    """A file copy that shares extents where the filesystem can (a reflink on btrfs), else a plain copy."""
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        try:
            import fcntl
            fcntl.ioctl(fo.fileno(), FICLONE, fi.fileno())
            return
        except (OSError, ImportError):
            pass
        shutil.copyfileobj(fi, fo, 1 << 24)


# Pose bones, constraints and the rest are reached from these; kept here so `from mkmmd.native.model import ...`
# finds the handle types.
__all__ = ["Scene", "IDs", "Foreign", "Own"]
