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
import functools
import gc
import json
import os
import queue
import shutil
import sys
import threading
import time

import numpy as np

from . import model_anim
from .model_anim import Action, AnimData, FCurve, LazyOwn, Own
from .model_base import PATH, Coll, Struct, mutating, resolve
from .model_objects import (
    DATA_KIND, ID, Armature, Camera, Collection, Curve, Key, Light, Material, Mesh, Object, SceneID, ShapeKey, World,
    active_material,
)
from .model_rna import NotInScene, NotModelled, Names, array_out, f32, num_in, num_out, order_key, table, unique_in

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
KINDS = {  # bpy.data collection -> (handle class, default name)
    "objects": (Object, "Object"), "meshes": (Mesh, "Mesh"), "armatures": (Armature, "Armature"),
    "curves": (Curve, "Curve"), "cameras": (Camera, "Camera"), "lights": (Light, "Light"),
    "actions": (Action, "Action"), "collections": (Collection, "Collection"), "shape_keys": (Key, "Key"),
    "worlds": (World, "World"), "materials": (Material, "Material"),
}
ID_KIND = {"OBJECT": "objects", "MESH": "meshes", "ARMATURE": "armatures", "CURVE": "curves", "CAMERA": "cameras",
           "LIGHT": "lights", "ACTION": "actions", "COLLECTION": "collections", "KEY": "shape_keys", "WORLD": "worlds",
           "MATERIAL": "materials"}
# datablocks the scene file names but does not hold: a pointer to one takes anything with that `id_type` and a name
FOREIGN = {"NodeTree": "NODETREE", "Image": "IMAGE", "Texture": "TEXTURE", "VectorFont": "FONT", "Text": "TEXT"}
model_anim.ID_CLASS.update({t: KINDS[k][0] for t, k in ID_KIND.items()}, SCENE=SceneID)  # a target may be the scene
FIXED = {"Object": Object, "Mesh": Mesh, "Armature": Armature, "Curve": Curve, "Camera": Camera, "Light": Light,
         "Action": Action, "Collection": Collection, "Key": Key, "World": World, "Material": Material}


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
        L = self._sc._doc.get(self._kind, ())  # an older scene file without the kind: none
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
        return len(self._recs())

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
        L = self._sc._doc.get(self._kind)
        if L and len(L) > self._off:  # a field the scene file's records of this kind lack is not added
            have = L[self._off]
            for k in [k for k in rec if k not in have]:
                del rec[k]
        rec["name"] = self.names().unique(name, self._default)
        if isinstance(rec.get("props"), dict) and "name" in rec["props"]:
            rec["props"]["name"] = rec["name"]
        self._insert(rec)
        sc = self._sc
        if sc._owners is not None:  # filed first: the hook is told which datablock
            sc._file(rec, (self._kind, rec["name"]))
        sc._changed(rec)
        return self._h(rec)

    def _insert(self, rec):
        L = self._sc._doc.setdefault(self._kind, [])
        i = bisect.bisect_right(L, order_key(rec["name"]), lo=self._off, key=lambda r: order_key(r["name"]))
        L.insert(i, rec)
        self._by[rec["name"]] = rec
        self.names().add(rec["name"], rec)

    def _take(self, rec):
        sc = self._sc
        if sc.before_read is not None:
            sc._reading(None, who=(self._kind, rec["name"]))
        sc._changed_all(keep_owners=True)
        sc._removed[(self._kind, rec["name"])] = sc._gen
        L = sc._doc[self._kind]
        for i in range(self._off, len(L)):
            if L[i] is rec:
                del L[i]
                break
        names = self.names()  # built before the record leaves `_by` (it is built from it)
        del self._by[rec["name"]]
        names.drop(rec["name"])

    def new(self, name, *args, **kw):
        return getattr(self._sc, f"_new_{self._kind}")(self, name, *args, **kw)

    def remove(self, h, do_unlink=True, do_id_user=True, do_ui_user=True):
        self._sc._remove(self, h)


class Scene:
    """The model of a scene file. `objects`, `meshes`, `armatures`, `curves`, `cameras`, `lights`, `actions`,
    `collections`, `shape_keys` are `bpy.data`'s; `scene` is the scene datablock (`bpy.context.scene`)."""

    _sc = property(lambda self: self)  # the scene of its own changes (model_base.mutating)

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
        self._gen = 0
        self._watched = {}  # id(array) -> (array, its bytes when last seen, its record): values that write through
        self._log = {}  # id(record or list) -> (it, the generation it last changed at)
        self._removed = {}  # (kind, name) -> generation
        self._all_gen = -1  # the last change that touched records anywhere (a rename, a remove, a merge)
        self._owners = None  # id(record or list) -> (kind, name), or ("fcurves", index) inside an F-curve
        self._topkey = {}  # id(record or list inside a datablock's record) -> the key of that record it is under
        self._hook_seen, self._hook_two = None, False  # the hook last called and whether it takes `attr`
        self._fc_ids = None  # id(F-curve record) -> its index
        self._writers = {}  # slot -> (the datablock's record, writer): store_values
        self._readers = {}  # slot -> (the datablock's record, reader or None): read_values
        self._unstored = set()  # slots the scene file does not keep (`storable`)
        self._lit = {}  # id(material record) -> (it, its hand-over record): Material.lit
        self._data_mats = {}  # id(mesh or curve record) -> (it, its materials): not in an older scene file
        self._keys_moved = False  # the key arrays are no longer the files read (absorb_keys): never copied
        self._fc_new = {}  # id(F-curve record) -> (it, the generation it was made at)
        self._wrote = None  # the last `write`: {path, gen, at: id(F-curve record) -> (it, [start, count], ext), n, m}
        self._prefixes = {}  # (kind, name, path) -> handle: store_values' resolution
        self._rl_names = {}  # id(list of records) -> (it, its length, name -> first index): RecList lookups
        self.before_read = None
        self._in_hook = False
        self.placer = None  # the backend's `place(ob, world)`: what `ob.matrix_world = M` calls
        self.foreign = {}  # id_type -> the backend's `get(name)` for datablocks it holds (NODETREE: a part's group)
        self._custom_ui = {}  # id(record) -> {name: id_properties_ui data}: not a scene file field (the dump has none)
        self._codes = {k: dict(v) for k, v in doc["enums"].items()}
        self._names = {k: {c: n for n, c in v.items()} for k, v in self._codes.items()}
        self._index()

    def _index(self):
        """What the model derives from the document: name indexes, children, animation data, drivers."""
        doc = self._doc
        self._ids = {}
        self._fc_index = {}
        self._stacks = {}
        self._bones = {}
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
        for an in self._doc["anim"]:  # drivers whose expression or variables changed: Blender's recorded rule
            for d in an["drivers"]:
                if d.get("is_simple_expression") is None:
                    model_anim.settle_simple(d)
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
        same = not self._keys_moved and self.path is not None and order == list(range(len(F))) \
            and not any(id(F[i]) in self._own for i in order)
        kept = self._kept_since_write(path)
        same = same and kept is None
        self._wrote = None
        t1 = time.perf_counter()
        recs = [F[i] for i in order]
        keys = None                    # the key arrays' writer (`_write_keys`): finished after scene.json
        if same:
            out["fcurves"] = F
            n, m = self._keys["key_frame"].shape[0], self._keys["key_ext_f32"].shape[0]
            for k in ARRAYS:
                _copy(os.path.join(self.path, doc["arrays"][k]["file"]), os.path.join(path, doc["arrays"][k]["file"]))
        elif kept is not None:
            out["fcurves"], n, m, keys = self._write_keys(path, recs, kept, self._wrote_n, self._wrote_m)
        else:
            out["fcurves"], n, m, keys = self._write_keys(path, recs)
        try:
            arrays = {k: dict(v) for k, v in doc["arrays"].items()}
            for k in ("key_frame", "key_value", "key_interp"):
                arrays[k]["shape"] = [n]
            arrays["key_ext_f32"]["shape"] = [m, 7]
            arrays["key_ext_u8"]["shape"] = [m, 3]
            out["arrays"] = arrays
            t2 = time.perf_counter()
            with open(os.path.join(path, "scene.json"), "wb") as f, _no_gc():
                if indent is None:  # one string: json.dump's chunked writes take 4 times as long
                    f.write(json.dumps(out, ensure_ascii=False, allow_nan=False,
                                       separators=(",", ":")).encode("utf-8"))
                else:  # the C encoder's text re-indented: the same bytes in half the time of Python's indenting
                    from .model_json import dumps_indented
                    f.write(dumps_indented(out, indent))
            t3 = time.perf_counter()
        finally:
            if keys is not None:
                keys.finish()
        t4 = time.perf_counter()
        self._wrote_n, self._wrote_m = n, m
        live_n = live_m = 0
        for w in out["fcurves"]:
            c = w["keys"][1]
            live_n += c
            live_m += 0 if w["ext"] is None else c
        self._wrote = {"path": os.path.realpath(path), "gen": self.generation, "live": (live_n, live_m),
                       "at": {id(r): (r, w["keys"], w["ext"]) for r, w in zip(recs, out["fcurves"])}}
        return {"keys": n, "ext": m, "curves": len(order), "appended": kept is not None,
                "seconds": {"prepare": t1 - t0, "keys": t2 - t1, "json": t3 - t2, "keys_wait": t4 - t3}}

    def written_at(self, path):
        """The scene file at `path` is the one this model was read from, byte for byte (a copy of its folder): a
        `write` there then appends the keys of the curves changed since the read (`_kept_since_write`) where it
        would write every curve's. The key files' rows are those `doc["arrays"]` gives, each curve's place its
        record's `keys` and `ext` as read (the changes since are in the change log from generation 0)."""
        if self._keys_moved:
            raise ValueError("written_at: the key arrays are no longer the files read")
        n, m = self._keys["key_frame"].shape[0], self._keys["key_ext_f32"].shape[0]
        live_n = live_m = 0
        at = {}
        for r in self._doc["fcurves"]:
            c = r["keys"][1]
            live_n += c
            live_m += 0 if r["ext"] is None else c
            at[id(r)] = (r, r["keys"], r["ext"])
        self._wrote_n, self._wrote_m = n, m
        self._wrote = {"path": os.path.realpath(path), "gen": 0, "live": (live_n, live_m), "at": at}

    DEAD_SHARE = 0.5  # a key file whose dead rows pass this share of its live ones is written whole by the next write

    def _kept_since_write(self, path):
        """When the last `write` was to `path` (or `written_at` named it) and its key files are as it left them:
        {id(F-curve record): (it, [start, count], ext)} of the curves written then whose keys and settings did not
        change since (a change of everything, a merge: None). The scene file's format places each curve's keys by
        its `keys` and `ext`, so a write there keeps those where they are and appends the others' (`_write_keys`).
        Appending leaves the replaced curves' rows dead in the files: past `DEAD_SHARE` of the live rows (handle
        rows apart), None, and the write is whole."""
        w = self._wrote
        if w is None or w["path"] != os.path.realpath(path):
            return None
        live_n, live_m = w["live"]
        if self._wrote_n - live_n > self.DEAD_SHARE * live_n or self._wrote_m - live_m > self.DEAD_SHARE * live_m:
            return None
        g = self.generation
        if self._all_gen > w["gen"]:
            return None
        for k in ARRAYS:
            f = os.path.join(path, self._doc["arrays"][k]["file"])
            per = {"key_ext_f32": 28, "key_ext_u8": 3, "key_interp": 1}.get(k, 4)
            want = (self._wrote_m if k.startswith("key_ext") else self._wrote_n) * per
            if not os.path.isfile(f) or os.path.getsize(f) != want:
                return None
        if g == w["gen"]:
            return w["at"]
        moved = {id(x) for x, _ in self._recent(self._log, w["gen"])}
        return {k: v for k, v in w["at"].items() if k not in moved}

    def _write_keys(self, path, recs, kept=None, n0=0, m0=0):
        """Streams the key arrays: curves not written in runs straight from the maps (one write a contiguous run),
        written ones a run of them at once from their own arrays. `kept` (`_kept_since_write`): the files there are
        appended to (`n0` keys and `m0` handle rows in them), a curve in `kept` keeps its place. The writes are a
        `_KeyWriter`'s, beside the caller: (records, keys, handle rows, the writer to `finish`)."""
        K = self._keys
        w = _KeyWriter({k: os.path.join(path, self._doc["arrays"][k]["file"]) for k in ARRAYS},
                       "ab" if kept is not None else "wb")
        put = w.put
        out = []
        n, m = n0, m0
        run = [0, 0]  # the pending run of keys [start, end) in the source
        xrun = [0, 0]  # of handle rows
        own, xown = [], []  # the pending run of written curves: their keys, those with handle rows

        def flush_keys():
            if run[1] > run[0]:
                for k in ("key_frame", "key_value", "key_interp"):
                    put(k, np.ascontiguousarray(K[k][run[0]:run[1]]).data)
            run[0] = run[1] = 0

        def flush_ext():
            if xrun[1] > xrun[0]:
                put("key_ext_f32", np.ascontiguousarray(K["key_ext_f32"][xrun[0]:xrun[1]]).data)
                put("key_ext_u8", np.ascontiguousarray(K["key_ext_u8"][xrun[0]:xrun[1]]).data)
            xrun[0] = xrun[1] = 0

        def flush_own():
            if own:
                co = np.concatenate([o.co for o in own])
                put("key_frame", co[:, 0].astype(np.float32).data)
                put("key_value", co[:, 1].astype(np.float32).data)
                put("key_interp", np.concatenate([o.ip for o in own]).astype(np.uint8, copy=False).data)
                own.clear()
            if xown:
                cat = lambda k: np.concatenate([getattr(o, k) for o in xown])  # noqa: E731
                put("key_ext_f32", np.concatenate([cat("hl"), cat("hr"), cat("bap")], 1).astype(np.float32).data)
                put("key_ext_u8", np.stack([cat("hlt"), cat("hrt"), cat("ease")], 1).astype(np.uint8).data)
                xown.clear()

        try:
            for rec in recs:
                p = kept.get(id(rec)) if kept is not None else None
                if p is not None and p[0] is rec:
                    out.append(dict(rec, keys=p[1], ext=p[2]))
                    continue
                o = self._own.get(id(rec))
                if o is None:
                    flush_own()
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
                own.append(o)
                x = bool((o.ip > 1).any())               # Own.ext's test: handle rows unless all constant or linear
                if x:
                    xown.append(o)
                out.append(dict(rec, keys=[n, c], ext=m if x else None))
                n += c
                m += c if x else 0
            flush_keys()
            flush_ext()
            flush_own()
        except BaseException:
            w.finish(raising=False)
            raise
        return out, n, m, w
    # --- changes -------------------------------------------------------------------------------------------------
    @property
    def generation(self):
        """A count of the changes to the scene: equal generations, the same scene file from `write`. Every write
        through a handle, an ID property or its UI data, keys, and every new, remove, link, unlink, rename counts
        (a refused write too); in-place writes into values handed out (an object's `location`, a keyframe's `co`)
        are found here by comparing them with what they held when last seen. `store_values` is not a change."""
        W = self._watched
        for k, (a, b, rec, base) in list(W.items()):
            if a.tobytes() != b:
                self._changed(rec, keys=True)  # found after the fact: no hook
                W[k] = (a, a.tobytes(), rec, base)
            if sys.getrefcount(a) <= base:  # nothing but the model holds it: no write can come unseen
                del W[k]
        return self._gen

    def mark(self):
        """The current generation, to ask `changes_since` later."""
        return self.generation

    def keys_changed_since(self, mark):
        """The F-curve indices whose keys or settings changed after `mark` when that is all that changed (no other
        record touched, no curve made, nothing removed or renamed), else None. No record-to-datablock map: cheap."""
        self.generation
        if self._all_gen > mark or any(v > mark for v in self._removed.values()) \
                or any(True for _ in self._recent(self._fc_new, mark)):
            return None
        fc = self._fc_map()
        out = set()
        for x, gen in self._recent(self._log, mark):
            i = fc.get(id(x))
            if i is None:
                return None
            out.add(i)
        return out

    def fcurves_touched_since(self, mark):
        """The F-curve indices made, or whose keys or settings were written, after `mark` (a removed curve's index
        too: it stays in the table, in no action). The other records written are not asked: no record-to-datablock
        map, so it costs what changed since `mark`, not the scene (a restored model's map is a walk of it all)."""
        self.generation                         # in-place writes into values handed out found and logged
        fc = self._fc_map()
        out = {fc[id(r)] for r, _ in self._recent(self._fc_new, mark) if id(r) in fc}
        rest = set()
        for x, _ in self._recent(self._log, mark):
            i = fc.get(id(x))
            if i is None:
                rest.add(id(x))
            else:
                out.add(i)
        if rest:                                # other records written: those under a curve's modifiers count
            mods = _Owners()
            for i, f in enumerate(self._doc["fcurves"]):
                if f["modifiers"]:
                    _own(f["modifiers"], i, mods)
            out.update(mods[k] for k in rest if k in mods)
        return out

    @staticmethod
    def _recent(log, mark):
        """The entries of `log` (kept in the order of their generations: a change moves its entry to the end) after
        `mark`, newest first: the cost is what changed, not what ever changed."""
        for e in reversed(log.values()):
            if e[1] <= mark:
                return
            yield e

    def changes_since(self, mark, keys_only=False):
        if keys_only:
            return self.keys_changed_since(mark)
        """What changed after `mark`: `{"generation", "all": True when a change may have touched records anywhere
        (a rename or a remove follows references; a merge), "keys": F-curve indices whose keys or settings were
        written, "fcurves_new": F-curve indices made, "records": (kind, name) of every other datablock whose record
        was touched (an object for its pose, constraints, modifiers, custom properties; ("scenes", name) for the
        scene, its collection, markers; an action for its curve list; the owner for its animation data), "removed":
        (kind, name)}`. `keys_only`: `keys_changed_since`."""
        g = self.generation
        fc = self._fc_map()
        out = {"generation": g, "all": self._all_gen > mark, "keys": set(), "fcurves_new": set(), "records": set(),
               "removed": {k for k, v in self._removed.items() if v > mark}}
        for r, gen in self._recent(self._fc_new, mark):
            if id(r) in fc:
                out["fcurves_new"].add(fc[id(r)])
        own = None
        rebuilt = False
        for x, gen in list(self._recent(self._log, mark)):
            i = fc.get(id(x))
            if i is not None:
                out["keys"].add(i)
                continue
            if own is None:
                own = self._owner_map()
            w = own.get(id(x))
            if w is None and not rebuilt:
                own = self._owner_map(extend=True, scene=False)  # new datablocks filed (cheap); else a rebuild, once
                w = own.get(id(x))
                if w is None:
                    own = self._owner_map(True)
                    w = own.get(id(x))
                rebuilt = True
            if w is None:  # a record no longer in the scene: forgotten, so it costs no rebuild again
                self._log.pop(id(x), None)
                continue
            (out["keys"] if w[0] == "fcurves" else out["records"]).add(w[1] if w[0] == "fcurves" else w)
        return out

    def _changed(self, *objs, keys=False):
        """Logs a change of `objs` (records or lists of them); a change that is not to keys first calls
        `before_read` (the lazy frame change happens before the scene is written to, as in Blender)."""
        if not keys and self.before_read is not None:
            self._reading(objs[0] if objs else None, change=True)
        self._gen += 1
        for o in objs:
            k = id(o)
            self._log.pop(k, None)  # kept in generation order (`_recent`)
            self._log[k] = (o, self._gen)

    def _changed_all(self, keep_owners=False):
        self._gen += 1
        self._all_gen = self._gen
        if not keep_owners:
            self._owners = None

    # an array the model watches is held by the watch list and the loop's name; a kept one also by its handle
    KEPT, ROW = 4, 3

    def _watch(self, a, rec, base):
        """Watches `a`, a value handed out that writes through (a kept array: `base` KEPT; a keyframe's row: ROW),
        until nothing but the model holds it."""
        if id(a) not in self._watched:
            self._watched[id(a)] = (a, a.tobytes(), rec, base)

    def _reading(self, rec, who=None, attr=None, change=False):
        """Calls `before_read(who, attr)` before a handle reads a stored value of `rec` or the scene is changed
        otherwise than in its keys: `who` the (collection, name) of the datablock holding `rec` (given for a remove
        or a rename: the datablock by its old name), None when it is not known cheaply (a record made outside the
        model); `attr` the top-level key of the datablock's record the read is under (a nested record's: the key
        holding it), None for a change or when not known. A hook taking one argument gets `who` only. The hook
        stays armed (its owner disarms it); reads it makes itself do not call it again."""
        if self._in_hook:
            return
        if rec is not None:
            w = self._owner_map().get(id(rec))
            if w is None and isinstance(rec, dict) and isinstance(rec.get("name"), str):
                # a datablock's own record not filed yet (put in the document outside `_add`): found by name
                for kind, c in self._ids.items():
                    if c._by.get(rec["name"]) is rec:
                        w = (kind, rec["name"])
                        self._file(rec, w)
                        break
            if w is not None and w[0] != "fcurves":
                who = w
            if change:
                attr = None
            else:
                k = self._topkey.get(id(rec))
                if k is not None:
                    # a pose bone's / rest bone's own record: "pose:" + the key read
                    attr = k + (attr or "") if k.endswith(":") else k
        h = self.before_read
        f = getattr(h, "__func__", h)  # a bound method is a new object on each assignment: its function is not
        if f is not self._hook_seen:
            self._hook_seen, self._hook_two = f, _takes_two(h)
        self._in_hook = True
        try:
            if self._hook_two:
                h(who, attr)
            else:
                h(who)
        finally:
            self._in_hook = False

    def _file(self, rec, owner, key=None):
        """Files `rec` (a datablock's record, or with `key` a record under that key of one) in the owner map. Under
        a pose bone (an object's `pose`) or a rest bone (an armature's `bones`) the key is "pose:<the bone record's
        key>" / "bones:<key>"; a bone's own record "pose:" / "bones:"."""
        if key is not None:
            _own(rec, owner, self._owners, self._topkey, key)
            return
        self._owners[id(rec)] = owner
        self._owners.held.append(rec)
        tk = self._topkey
        for k, v in rec.items():
            if isinstance(v, (dict, list)):
                _own(v, owner, self._owners, tk, k)
                bones = v.get("bones") if k == "pose" and isinstance(v, dict) else v if k == "bones" else None
                if isinstance(bones, list):
                    for b in bones:
                        if isinstance(b, dict):
                            tk[id(b)] = k + ":"
                            for kk, vv in b.items():
                                if isinstance(vv, (dict, list)):
                                    _own(vv, owner, self._owners, tk, f"{k}:{kk}")

    def _fc_map(self):
        """id(F-curve record) -> its index in `doc["fcurves"]`. The table only grows (a curve removed stays in it,
        unlinked; a merge reindexes): new curves are added, the map is not rebuilt."""
        F = self._doc["fcurves"]
        m = self._fc_ids
        if m is None:
            m = self._fc_ids = {id(r): i for i, r in enumerate(F)}
        elif len(m) < len(F):
            for i in range(len(m), len(F)):
                m[id(F[i])] = i
        return m

    def _owner_map(self, rebuild=False, extend=False, scene=True):
        """id(record or list) -> its datablock (kind, name); `_topkey`: id -> the datablock record's key it is
        under. `extend`: the map kept, datablock and animation records it does not hold yet (a merged part's) and
        F-curves added since filed; `scene`: the scene's own records walked again too (what a merge appends to)."""
        if self._owners is not None and not rebuild and not extend:
            return self._owners
        old = self._owners if extend and self._owners is not None else None
        if old is None:
            self._owners, self._topkey, self._owners_nf = _Owners(), {}, 0
        m = self._owners
        doc = self._doc
        for kind in KINDS:
            off = 1 if kind == "collections" else 0
            for r in doc.get(kind, ())[off:]:
                if old is None or id(r) not in m:
                    self._file(r, (kind, r["name"]))
        if old is None or scene:
            sc = ("scenes", doc["scene"]["name"])
            _own(doc["scene"], sc, m)
            _own(doc["collections"][0], sc, m)
            _own(doc["view_layers"], sc, m)
        for a in doc["anim"]:
            if old is None or id(a) not in m:
                self._file(a, (a["owner"]["collection"], a["owner"]["name"]), "animation_data")
        F = doc["fcurves"]
        for i in range(self._owners_nf, len(F)):  # the table only grows: the curves added since
            f = F[i]
            for x in f["modifiers"]:
                _own(x, ("fcurves", i), m)
            m[id(f["modifiers"])] = ("fcurves", i)
            m.held.append(f["modifiers"])
        self._owners_nf = len(F)
        return m

    def _adopt(self, rec, under):
        """A record made inside another (a constraint in a stack): filed under the same datablock."""
        if self._owners is not None:
            w = self._owners.get(id(under))
            if w is not None:
                _own(rec, w, self._owners, self._topkey, self._topkey.get(id(under)))

    # --- write-back ----------------------------------------------------------------------------------------------
    def store_values(self, slots, values):
        """Stores evaluated values as Blender's frame change leaves them in the data, unchecked and not a change
        (`generation` stays): `slots` [(collection, name, data path, index)], `values` the values as Blender's
        setters store them (a float in 32 bits, an integer truncated, a boolean 0/1). A slot resolves once (its
        datablock's record, the record and key to write; also a vector a handle has handed out, which then shows
        the value); `before_read` is not called."""
        hook, self.before_read = self.before_read, None
        try:
            W = self._writers
            cur = {}  # (kind, name) -> its record now: looked up once a call
            for slot, v in zip(slots, values):
                w = W.get(slot)
                k = slot[0], slot[1]
                r = cur.get(k, cur)
                if r is cur:
                    r = cur[k] = self._coll(k[0])._by.get(k[1])
                if w is None or r is not w[0]:
                    w = W[slot] = self._writer(*slot)
                w[1](v)
        finally:
            self.before_read = hook

    def storable(self, slots):
        """Which of `slots` the scene file keeps (a bool array): each resolved once (its writer kept for
        `store_values`); one the file does not keep (an add-on's property: NotInScene) is remembered as such.
        Slots of one datablock resolve it once."""
        W, bad = self._writers, self._unstored
        out = np.ones(len(slots), bool)
        h0s = {}
        for j, s in enumerate(slots):
            if s in W:
                continue
            if s in bad:
                out[j] = False
                continue
            k = s[0], s[1]
            h0 = h0s.get(k)
            if h0 is None:
                h0 = h0s[k] = self._coll(k[0])[k[1]]
            try:
                W[s] = self._writer(*s, h0=h0)
            except NotInScene:
                bad.add(s)
                out[j] = False
        return out

    def read_values(self, slots):
        """The stored values at `slots` (store_values' tuples) as float64, NaN where the scene file does not keep
        one (or it is not a number); each slot resolved once, a datablock once a call; `before_read` not called."""
        R = self._readers
        out = np.full(len(slots), np.nan)
        cur = {}
        for j, s in enumerate(slots):
            k = s[0], s[1]
            r = cur.get(k, cur)
            if r is cur:
                r = cur[k] = self._coll(k[0])._by.get(k[1])
            if r is None:
                continue
            f = R.get(s)
            if f is None or f[0] is not r:
                try:
                    f = R[s] = (r, self._reader(*s))
                except (NotInScene, KeyError, IndexError, AttributeError, TypeError, ValueError):
                    f = R[s] = (r, None)
            if f[1] is not None:
                try:
                    out[j] = f[1]()
                except (TypeError, ValueError, IndexError, KeyError):
                    pass
        return out

    def _reader(self, kind, name, path, index):
        h0 = self._coll(kind)[name]
        prefix, last = _split_path(path)
        c = self._prefixes.get((kind, name, prefix))
        if c is not None and c[0] is h0._rec:
            h = c[1]
        else:
            h = h0
            for t in PATH.finditer(prefix):
                h = getattr(h, t[1]) if t[1] is not None else h[_key(t[2])]
            self._prefixes[(kind, name, prefix)] = (h0._rec, h)
        if last.startswith("["):  # an ID property
            key = _key(last[1:-1])
            c = h._rec["custom"]

            def rd():
                x = c[key]
                return float(num_in(x[index] if isinstance(x, list) else x))
            return rd
        attr = last
        raw, found = h._raw(attr)
        if not found and not (h._arr is not None and attr in h._arr):
            raise NotInScene(f"read_values: {kind} '{name}' {path}")

        def rd():
            a = h._arr.get(attr) if h._arr is not None else None
            if a is not None:
                return float(a.reshape(-1)[index])
            x = h._raw(attr)[0]
            return float(num_in(x[index] if isinstance(x, list) else x))
        return rd

    def _writer(self, kind, name, path, index, h0=None):
        if h0 is None:
            h0 = self._coll(kind)[name]
        prefix, last = _split_path(path)
        c = self._prefixes.get((kind, name, prefix))
        if c is not None and c[0] is h0._rec:
            h = c[1]
        else:
            h = h0
            for t in PATH.finditer(prefix):
                h = getattr(h, t[1]) if t[1] is not None else h[_key(t[2])]
            self._prefixes[(kind, name, prefix)] = (h0._rec, h)
        if last.startswith("["):  # an ID property
            key = _key(last[1:-1])
            c = h._rec["custom"]

            def w(v):
                old = c[key]
                if isinstance(old, list):
                    old[index] = _like(old[index], v)
                else:
                    c[key] = _like(old, v)

            return h0._rec, w
        attr = last
        raw, found = h._raw(attr)
        kept = h._arr is not None and attr in h._arr
        if not found and not kept:
            raise NotInScene(f"store_values: {kind} '{name}' {path}")
        p = (h._schema() or {}).get(attr)
        if not kept and type(h)._store is Struct._store:
            # the record's own places (what Struct._store writes), resolved once; a kept array handed out later
            # takes the general path
            rec, g = h._rec, h._gen()
            conts = [rec] if attr in h.TOP else []
            if g is not None and not any(d is g for d in conts):
                conts.append(g)
            src = next(d for d in conts if attr in d)  # where `_raw` found it
            if isinstance(raw, list):
                def w(v):
                    if h._arr is not None and attr in h._arr:
                        return slow(v)
                    lst = list(src[attr])
                    lst[index] = _like(lst[index], v)
                    for d in conts:
                        d[attr] = lst
            else:
                def w(v):
                    if h._arr is not None and attr in h._arr:
                        return slow(v)
                    x = _like(src[attr], v)
                    for d in conts:
                        d[attr] = x
            slow = self._slow_writer(h, attr, index, p, raw, kept)
            return h0._rec, w
        return h0._rec, self._slow_writer(h, attr, index, p, raw, kept)

    def _slow_writer(self, h, attr, index, p, raw, kept):
        """The general writer: through the handle's `_store` (a kept array updated and re-stored)."""
        if isinstance(raw, list) or kept:
            def w(v):
                a = h._arr.get(attr) if h._arr is not None else None
                if a is not None:
                    a.reshape(-1)[index] = v
                    x = self._watched.get(id(a))
                    if x is not None:
                        self._watched[id(a)] = (a, a.tobytes(), h._rec, x[3])
                    h._store(attr, array_out(p, a))
                else:
                    lst = list(h._raw(attr)[0])
                    lst[index] = _like(lst[index], v)
                    h._store(attr, lst)
        else:
            def w(v):
                h._store(attr, _like(h._raw(attr)[0], v))
        return w

    # --- keys in bulk -------------------------------------------------------------------------------------------
    def write_keys_many(self, items):
        """Many curves' keys written and updated as one change: see `model_anim.write_keys_many`."""
        model_anim.write_keys_many(self, items)

    def key_columns(self, indices):
        """The keys of the F-curves at `indices` (positions in `doc["fcurves"]`, `FCurve.index`) as columns:
        `key_start` [C+1] uint64 (curve c's keys are rows key_start[c]:key_start[c+1]), `key_frame`, `key_value`
        float32, `key_interp` uint8 [N]; `ext_start` [C] int64 (its first handle row, -1 for a curve whose keys are
        all constant or linear), `key_ext_f32` [M, 7], `key_ext_u8` [M, 3] (the scene file's layout). Curves not
        written are copied from the maps in runs (curves contiguous both in the maps and in the columns: one copy),
        written ones from their own arrays."""
        F = self._doc["fcurves"]
        K = self._keys
        idx = np.asarray(indices, np.int64).reshape(-1)
        C = len(idx)
        cnt = np.empty(C, np.int64)
        src = np.full(C, -1, np.int64)
        esrc = np.full(C, -1, np.int64)
        own, ext_own = {}, {}
        for j, i in enumerate(idx.tolist()):
            r = F[i]
            o = self._own.get(id(r))
            if o is None:
                src[j], cnt[j] = r["keys"]
                if r["ext"] is not None:
                    esrc[j] = r["ext"]
            else:
                own[j] = o
                cnt[j] = len(o)
                x = o.ext()
                if x is not None:
                    ext_own[j] = x
        start = np.zeros(C + 1, np.int64)
        np.cumsum(cnt, out=start[1:])
        has_ext = (esrc >= 0)
        has_ext[list(ext_own)] = True
        ecnt = np.where(has_ext, cnt, 0)
        estart = np.zeros(C + 1, np.int64)
        np.cumsum(ecnt, out=estart[1:])
        N, M = int(start[-1]), int(estart[-1])
        out = {"key_start": start.astype(np.uint64), "key_frame": np.empty(N, np.float32),
               "key_value": np.empty(N, np.float32), "key_interp": np.empty(N, np.uint8),
               "ext_start": np.where(has_ext, estart[:-1], -1).astype(np.int64),
               "key_ext_f32": np.empty((M, 7), np.float32), "key_ext_u8": np.empty((M, 3), np.uint8)}
        for a, b, n in _runs(start[:-1], src, cnt):
            for k in ("key_frame", "key_value", "key_interp"):
                out[k][a:a + n] = K[k][b:b + n]
        for a, b, n in _runs(estart[:-1], esrc, cnt):
            out["key_ext_f32"][a:a + n] = K["key_ext_f32"][b:b + n]
            out["key_ext_u8"][a:a + n] = K["key_ext_u8"][b:b + n]
        for j, o in own.items():
            a, b = start[j], start[j + 1]
            out["key_frame"][a:b] = o.co[:, 0]
            out["key_value"][a:b] = o.co[:, 1]
            out["key_interp"][a:b] = o.ip
            x = ext_own.get(j)
            if x is not None:
                out["key_ext_f32"][estart[j]:estart[j + 1]] = x[0]
                out["key_ext_u8"][estart[j]:estart[j + 1]] = x[1]
        return out

    def put_keys(self, indices, cols):
        """Replaces the keys of the F-curves at `indices` with `cols` (the layout of `key_columns`; `ext_start` -1:
        no handle rows, the handles at the keys with a new key's types). Stored as given (no `update`), one keys
        change for all, without `before_read`. The curves' arrays are views of one set of buffers (no copy a
        curve)."""
        F = self._doc["fcurves"]
        st = np.asarray(cols["key_start"], np.int64)
        idx = np.asarray(indices, np.int64).reshape(-1)
        if len(st) != len(idx) + 1:
            raise ValueError(f"put_keys: {len(idx)} curves, key_start has {len(st)} entries (curves + 1)")
        es = np.asarray(cols.get("ext_start", np.full(len(idx), -1)), np.int64)
        recs = [F[i] for i in idx.tolist()]
        for i, r in zip(idx.tolist(), recs):
            if r.get("sampled"):
                raise NotModelled(f"put_keys: F-curve {i} ('{r['data_path']}')", "a curve of baked samples")
        a0, b0 = int(st[0]) if len(st) else 0, int(st[-1]) if len(st) else 0
        N = b0 - a0
        co = np.empty((N, 2))
        co[:, 0] = np.asarray(cols["key_frame"], np.float32)[a0:b0]
        co[:, 1] = np.asarray(cols["key_value"], np.float32)[a0:b0]
        ip = np.asarray(cols["key_interp"], np.uint8)[a0:b0].copy()
        t = table().templates["keyframe"]["record"]
        C = self._codes
        dflt = ((t["back"], t["amplitude"], t["period"]),
                (C["handle_type"][t["handle_left_type"]], C["handle_type"][t["handle_right_type"]],
                 C["easing"][t["easing"]]))
        ext = np.flatnonzero(es >= 0)
        rows = {}
        if len(ext):  # the handle rows copied once (the caller's columns may change), a curve's a view of them
            n = (st[1:] - st[:-1])[ext]
            e0 = es[ext]
            if (e0[1:] == e0[:-1] + n[:-1]).all():  # the rows one run (a hold's): copied as a slice
                f = np.array(np.asarray(cols["key_ext_f32"], np.float32)[e0[0]:e0[0] + n.sum()])
                u = np.array(np.asarray(cols["key_ext_u8"], np.uint8)[e0[0]:e0[0] + n.sum()])
            else:
                src = np.repeat(e0 - np.cumsum(n) + n, n) + np.arange(n.sum())
                f = np.asarray(cols["key_ext_f32"], np.float32)[src]
                u = np.asarray(cols["key_ext_u8"], np.uint8)[src]
            at = np.zeros(len(ext) + 1, np.int64)
            at[1:] = np.cumsum(n)
            for c, j in enumerate(ext.tolist()):
                rows[j] = (f[at[c]:at[c + 1]], u[at[c]:at[c + 1]])
        self._changed(*recs, keys=True)
        for j, r in enumerate(recs):
            a, b = st[j] - a0, st[j + 1] - a0
            o = LazyOwn.__new__(LazyOwn)  # the handle columns made when first used
            o.co, o.ip = co[a:b], ip[a:b]
            ef, eu = rows.get(j, (None, None))
            o._src = (ef, eu) + dflt
            self._own[id(r)] = o

    # --- merging -------------------------------------------------------------------------------------------------
    def absorb_keys(self, arrays):
        """The key arrays after records were appended to the document (a part merged): `arrays` by the names of
        `doc["arrays"]`, their first rows the old ones unchanged (curves not written keep their offsets)."""
        for k in ARRAYS:
            a = arrays[k]
            if len(a) < len(self._keys[k]):
                raise ValueError(f"absorb_keys: {k} has {len(a)} rows, fewer than the {len(self._keys[k])} held")
            self._keys[k] = a
            self._doc["arrays"][k]["shape"] = list(a.shape)
        self._keys_moved = True
        self._changed_all(keep_owners=True)  # keys only: no record moved

    def reindex(self):
        """Rebuilds what the model derives from the document after records were added to it in place (a part
        merged): handles held stay valid (they are their records'); a change of everything."""
        self._index()
        self._fc_ids = None
        self._writers = {}
        self._readers = {}
        self._prefixes = {}
        self._changed_all(keep_owners=True)
        if self._owners is not None:
            self._owner_map(extend=True)  # the merged records filed; the rest kept (a rebuild a merge was seconds)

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
    worlds = property(lambda self: self._coll("worlds"))
    materials = property(lambda self: self._coll("materials"))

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
        self._lit.pop(id(rec), None)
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
        get = self.foreign.get(raw["id_type"])
        if get is not None:  # a datablock the backend holds (a part's node group): its handle
            h = get(raw["name"])
            if h is not None:
                return h
        return Foreign(raw)

    def _idref_of(self, v, fixed, what):
        if v is None:
            return None
        cls = FIXED.get(fixed)
        ok = isinstance(v, ID) and (fixed == "ID" or (cls is not None and isinstance(v, cls)))
        if not ok and fixed in FOREIGN and getattr(v, "id_type", None) == FOREIGN[fixed] and \
                isinstance(getattr(v, "name", None), str):
            return {"id_type": FOREIGN[fixed], "name": v.name}  # a datablock the scene file names only (a part's)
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
        """`scene.objects` in Blender's order (recorded: tests/data/native_model_scene_objects.json): the scene's
        collection's objects in link order, then each child collection's, depth first in link order, each object
        once."""
        by = {c["name"]: c for c in self._doc["collections"]}
        seen, out = set(), []

        def walk(c):
            for n in c["objects"]:
                if n not in seen:
                    seen.add(n)
                    out.append(self._handle(self.objects._by[n], Object))
            for k in c["children"]:
                walk(by[k])

        walk(self._doc["collections"][0])
        return Coll(out)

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
        if "material_slots" in rec and object_data is not None and object_data.KIND in ("meshes", "curves"):
            rec["material_slots"] = [{"link": "DATA", "material": n} for n in object_data.materials._names()]
            active_material(rec)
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

    def _new_worlds(self, coll, name):
        return coll._add(table().record("world"), name)

    def _new_materials(self, coll, name):
        return coll._add(table().record("material"), name)

    def _new_shape_keys(self, coll, name):
        raise NotModelled("bpy.data.shape_keys.new", "Blender has none: shape_key_add")

    def _new_fcurve(self, rec):
        self._changed(rec, keys=True)
        self._fc_new.pop(id(rec), None)
        self._fc_new[id(rec)] = (rec, self._gen)
        self._doc["fcurves"].append(rec)
        return len(self._doc["fcurves"]) - 1

    def _shape_key_add(self, ob, name):
        """`Object.shape_key_add`: a change of the object, every object of its data, the data and its key (all
        logged); the new block filed under its key."""
        if ob.type not in ("MESH", "CURVE"):
            raise NotModelled(f"Object.shape_key_add on a {ob.type}")
        self._changed(ob._rec)  # the hook first, as every change
        data = ob.data
        kname = data._rec.get("shape_keys")
        # with keys its active one is a struct, which the scene file does not keep on an object (as Blender's dump):
        # every object of the data loses the empty pointer
        users = []
        for o in self._doc["objects"]:
            if o["data"] == data.name and DATA_KIND.get(o["type"]) == data.KIND:
                o["props"].pop("active_shape_key", None)
                users.append(o)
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
        self._changed(data._rec, key._rec, *users, keys=True)  # logged; the hook was called above
        self._adopt(b, key._rec)
        return self._handle(b, ShapeKey, key)

    # --- renaming and removing -----------------------------------------------------------------------------------
    def _rename(self, h, v):
        coll = self._coll(h.KIND)
        rec = h._rec
        old = rec["name"]
        new = coll.names().unique(v, coll._default, owner=rec)
        if new == old:
            return
        if self.before_read is not None:
            self._reading(None, who=(h.KIND, old))
        self._changed_all(keep_owners=True)
        coll._take(rec)
        rec["name"] = new
        if isinstance(rec.get("props"), dict) and "name" in rec["props"]:
            rec["props"]["name"] = new
        coll._insert(rec)
        self._refs(h.ID_TYPE, h.KIND, old, new)
        if self._owners is not None:  # its records filed under the new name
            _own(rec, (h.KIND, new), self._owners)
            for a in self._doc["anim"]:
                if a["owner"]["collection"] == h.KIND and a["owner"]["name"] == new:
                    _own(a, (h.KIND, new), self._owners)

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
            kids = self._children_of.pop(old, None)
            if kids is not None and new is not None:
                self._children_of[new] = kids
            for names in self._children_of.values():  # its name among its parent's children
                if old in names:
                    names[names.index(old)] = new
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
        if kind == "materials":
            for o in doc["objects"]:
                for sl in o.get("material_slots", ()):
                    if sl["material"] == old:
                        sl["material"] = new
            for d in doc["meshes"] + doc["curves"]:
                if "materials" in d:
                    d["materials"] = [new if x == old else x for x in d["materials"]]
            for _, L in self._data_mats.values():
                L[:] = [new if x == old else x for x in L]
        if kind == "worlds" and doc["scene"].get("world") == old:
            doc["scene"]["world"] = new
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
        a = self._anim.get((idb.KIND, idb.name, getattr(type(idb), "EMBEDDED", None)))
        return None if a is None else self._handle(a, AnimData, idb)

    def _anim_create(self, idb):
        """`idb`'s animation data, made when it has none; an embedded owner (a material's `node_tree`) is written
        as Blender's dump does: its datablock's collection and name, `embedded` its name."""
        h = self._anim_of(idb)
        if h is not None:
            return h
        e = getattr(type(idb), "EMBEDDED", None)
        a = table().record("anim")
        a["owner"] = {"collection": idb.KIND, "name": idb.name, "embedded": e}
        self._doc["anim"].append(a)
        self._anim[(idb.KIND, idb.name, e)] = a
        return self._handle(a, AnimData, idb)

    def _anim_clear(self, idb):
        a = self._anim.pop((idb.KIND, idb.name, getattr(type(idb), "EMBEDDED", None)), None)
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


class _Owners(dict):
    """id(record or list) -> its datablock. Each object filed is kept alive as long as the map (`held`): an address
    freed while its entry stands would be taken by another record, whose changes then count as the first one's."""

    __slots__ = ("held",)

    def __init__(self):
        self.held = []


def _own(x, owner, m, keys=None, key=None):
    """Files every dict and list under `x` (and `x`) under `owner` (and in `keys` under `key`, when given). A list
    of numbers or strings (a matrix, a vertex column) is filed without walking its items."""
    held = m.held.append
    stack = [x]
    scalar = (int, float, str)
    tk = keys if key is not None else None
    while stack:
        y = stack.pop()
        m[id(y)] = owner
        held(y)
        if tk is not None:
            tk[id(y)] = key
        if isinstance(y, dict):
            it = y.values()
        elif y and isinstance(y[0], scalar) and isinstance(y[-1], scalar):
            continue
        else:
            it = y
        for v in it:
            if isinstance(v, (dict, list)):
                stack.append(v)


def _takes_two(f):
    """Whether the hook `f` takes a second positional argument (`attr`)."""
    import inspect
    try:
        ps = list(inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind == p.VAR_POSITIONAL for p in ps):
        return True
    return len([p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) >= 2


@functools.lru_cache(maxsize=65536)
def _split_path(path):
    """A data path as (the path to its owner, its last step: a name or `[...]`)."""
    toks = list(PATH.finditer(path))
    if not toks or toks[-1].end() != len(path) or any(a.end() != b.start() for a, b in zip(toks, toks[1:])) \
            or toks[0].start() != 0:
        raise ValueError(f"store_values: '{path}' is not a path")
    t = toks[-1]
    return path[:t.start()], (t[1] if t[1] is not None else f"[{t[2]}]")


def _runs(dst, src, cnt):
    """(destination, source, rows) of the copies that move rows `src[c]:src[c] + cnt[c]` to `dst[c]` for every `c`
    with `src[c] >= 0`, neighbours contiguous in both merged into one copy."""
    out = []
    for d, s, n in zip(dst.tolist(), src.tolist(), cnt.tolist()):
        if s < 0 or n == 0:
            continue
        if out and out[-1][0] + out[-1][2] == d and out[-1][1] + out[-1][2] == s:
            out[-1][2] += n
        else:
            out.append([d, s, n])
    return out


def _key(tok):
    return tok[1:-1].replace('\\"', '"').replace("\\\\", "\\") if tok.startswith('"') else int(tok)


def _like(old, v):
    """`v` as the stored value's type: a boolean, an integer, else a float (as Blender stores it)."""
    if isinstance(old, bool):
        return bool(v)
    if isinstance(old, int):
        return int(v)
    return num_out(v)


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


class _KeyWriter:
    """The key arrays' files written on a thread of their own, in the order the buffers are put, while the caller
    goes on (scene.json is encoded meanwhile: a file write releases the GIL). `finish` waits for the writes, closes
    the files and raises the first write's error."""

    def __init__(self, paths, mode):
        self.files = {k: open(p, mode) for k, p in paths.items()}
        self.q = queue.SimpleQueue()
        self.error = None
        self.t = threading.Thread(target=self._run, name="mk-scene-keys", daemon=True)
        self.t.start()

    def put(self, k, buf):
        self.q.put((k, buf))

    def _run(self):
        while (job := self.q.get()) is not None:
            if self.error is None:
                try:
                    self.files[job[0]].write(job[1])
                except BaseException as e:     # kept for `finish`; the queue is still drained
                    self.error = e

    def finish(self, raising=True):
        self.q.put(None)
        self.t.join()
        for f in self.files.values():
            try:
                f.close()
            except OSError as e:
                self.error = self.error or e
        if raising and self.error is not None:
            raise self.error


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


mutating(Scene, "_reparent", "_anim_create", "_anim_clear", "_driver_add", "_driver_remove",
         subject=lambda self, h, *a, **k: h._rec)
mutating(Scene, "_driver_remove_fc", subject=lambda self, ad, fc: (ad._rec, fc._rec))
