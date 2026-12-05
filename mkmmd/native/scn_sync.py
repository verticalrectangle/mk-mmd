"""The native backend's bridge to the evaluator: the model's scene (`mkmmd.native.model.Scene`) kept in step with a
`mkr-rig` scene in this process (`mkmmd.native.rig`), and Blender's frame change on the stored data.

`Sync.scene()` gives a `rig.Scene` of the model as it stands, taking only what changed since it last looked (the
model's `mark` / `changes_since`):
- nothing: the scene and its samplers as they are;
- only keys of existing F-curves (the common case: a stage writes curves, then samples): the written curves' keys
  are appended to the key buffer and handed over with `rig.Scene.set_keys` (a new version of the parsed scene; the
  samplers rebuild their evaluator on their next call);
- anything else (a new curve, object, constraint, property...): the model's `scene.json` is made and opened again
  (`rig.open_parts`) with the key arrays: the read ones as they are (memory maps, no copy) when no curve was written,
  else one buffer of the read keys and the written curves' after them (the read part copied once; later writes
  appended).

The frame change (Blender's, on the stored data: every animated property's value on the frame, every object's stored
matrices, saved bounds) is lazy and costs what is read: `Sync.owe` pins the evaluator's version; `Sync.take` (at the
first stored read or write after it, the model's `before_read(who)`) evaluates the scene on that frame once
(`rig.Scene.settle`) and logs it; `Sync.stand(who)` writes into datablock `who` only what the logged frame changes
leave there (the last values, the matrices of the last one that moved it with the values they were computed from,
bounds and dimensions of the last one that covered it). `stand()` (a save) writes everything, once."""

import copy
import json
import re
import time

import numpy as np

from . import rig
from .model_rna import NotModelled, num_out

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
DATA_KIND = {"MESH": "meshes", "CURVE": "curves", "SURFACE": "curves", "FONT": "curves", "CAMERA": "cameras",
             "LIGHT": "lights", "ARMATURE": "armatures"}
KINDS = ("objects", "meshes", "armatures", "curves", "cameras", "lights", "actions", "collections", "shape_keys")
PATCH_KINDS = KINDS + ("materials", "worlds")   # the datablocks a structural patch hands over as records
PATCH = True    # structural changes as patches of the evaluator's scene (`Sync._patch`), not the whole text
KEEP = 8        # logged frame changes an object read decides at most (the older ones are decided whole: `take`)
_CHANNELS = frozenset(("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"))
_NODE_INPUT = re.compile(r'nodes\["((?:[^"\\]|\\.)*)"\]\.inputs\[(\d+)\]\.default_value$')   # a node tree's slot
_CUSTOM = re.compile(r'\["((?:[^"\\]|\\.)*)"\]$')        # an ID property's data path
_SEG = re.compile(r'(pose|bones)\.?(?:bones)?\["(?:[^"\\]|\\.)*"\]\.([A-Za-z_][A-Za-z_0-9]*)|[A-Za-z_][A-Za-z_0-9]*')
_KEY_VALUE = re.compile(r'key_blocks\["((?:[^"\\]|\\.)*)"\]\.value$')   # a shape key block's value slot
_TRANSFORM_VARS = {"TRANSFORMS": 1, "ROTATION_DIFF": 2, "LOC_DIFF": 2}   # a driver variable reading transforms:
#                                                                         how many of its targets it reads
DEFORMS = frozenset({"ARMATURE", "MESH_CACHE"})   # modifiers a saved mesh box follows (`rig.Scene.skin`)
WRITTEN = {"objects": frozenset(("matrix_world", "matrix_local", "matrix_basis", "bound_box", "dimensions", "props")),
           "curves": frozenset(("texspace_location", "texspace_size", "bound_box", "props"))}   # by any frame change


class _Debt:
    """A frame change owed (`Sync.owe`): its frame, the rig scene pinned then, `names` (None: every object; else
    the objects evaluated), `values` (False: `update`'s: matrices and bounds only), `shown` (objects evaluated as
    shown whatever their keyed hide_viewport, which is written False: Blender's scope.only putting back what it hid,
    `Sync._put_back`), `driven` (empty, or the only slots written: driver results, matrices from the stored
    channels: the update after scope.only put back objects it hid, not animated again: `Sync._driven_back`)."""

    __slots__ = ("frame", "rs", "names", "values", "held", "shown", "driven")

    def __init__(self, frame, rs, names, values, held=False, shown=frozenset(), driven=frozenset()):
        self.frame, self.rs, self.names, self.values, self.held, self.shown = frame, rs, names, values, held, shown
        self.driven = driven

    @property
    def whole(self):
        return self.names is None and self.values

class _Taken:
    """A frame change taken (`Sync.take`), evaluated as it is read: its frame, `ev` (the rig scene pinned then: what
    evaluates it), `rs` (the same, None once a whole one follows: bounds need it), `names` / `own` (the objects /
    datablocks it covers, None: all), `units` (`Sync._slot_units`, None: matrices and bounds only), `pos` {object:
    its index in `settle_info`'s objects}; what is evaluated of it: `vals` [S] and `W` [N, 4, 4] (float64, the
    evaluator's bits), `got_s` / `got_w` (which; None: all, `settle`); `moved` / `wrote` {object: bool} (its
    evaluated world matrix differs from the stored one / it rewrites the stored matrices: moved, or its parent
    moved, and covered), decided object by object in the log's order (`Sync._decide`); `shown`, `driven`
    (`_Debt`'s)."""

    __slots__ = ("frame", "ev", "rs", "names", "own", "units", "pos", "vals", "W", "got_s", "got_w", "moved",
                 "wrote", "shown", "driven")

    def __init__(self, frame, rs, names, own, units, pos, shown=frozenset(), driven=frozenset()):
        self.frame, self.ev, self.rs, self.names, self.own, self.units, self.pos = \
            frame, rs, rs, names, own, units, pos
        self.vals = self.W = None
        self.got_s = self.got_w = False
        self.moved, self.wrote = {}, {}
        self.shown, self.driven = shown, driven



class Sync:
    def __init__(self, model):
        self.m = model
        self.rs = None          # the rig.Scene
        self.mark = None        # the model's mark it stands for
        self.samplers = {}      # request key -> rig.Sampler on self.rs
        self.buf = None         # {array: ndarray with room}: the read keys, then the written curves'
        self.merge = None       # (mark before, mark after) of the part merged last on an evaluator in step
        self.used = None        # (keys, ext rows) of self.buf handed over
        self.times = {"json": 0.0, "open": 0.0, "opens": 0, "set_keys": 0.0, "key_updates": 0, "syncs": 0}
        self.unsettled = {}     # what could not be written back, and why
        self.unstored_slots = set()   # animated slots the scene file does not keep (`_storable`)
        self.debts = []         # frame changes owed, not taken yet (`owe`, `take`)
        self.log = []           # frame changes taken, not yet written everywhere: [_Taken]
        self.paid = {}          # datablock (collection, name) -> how much of `log` is written there
        self.paid_m = {}        # object name -> how much of `log` is written into its matrices (`stand(matrices=)`)
        self.paid_v = {}        # datablock -> how much of `log` its values are written for (`stand(matrices=)`)
        self._mat = {}          # object name -> the float32 matrix_world the log writes there last (as decided)
        self._next = {}         # object name -> how much of `log` is decided for it (`_decide`)
        self._pos = None        # (settle_info objects, {name: index}) last seen
        self._rc = None         # (model mark, {object name: record}) (`_recs`)
        self._hides = None      # (settle_info slots, {object: its hide_viewport slot}) (`_hides_of`)
        self._kept = None       # (model mark, `_hides_of`, those of it no evaluated object needs) (`_hide_slots`)
        self._need = None       # [model mark, rows, ...] (`_need_rows`)
        self._chs = None        # (settle_info slots, {object: {(channel path, index): slot}}) (`_reshow`)
        self._kss = None        # (settle_info slots, {shape key: {block: slot}}) (`_keys_moved`)
        self._done = 0          # how much of `log` is decided for every object (`_decide_all`)
        self._based = model.mark()  # the model's mark `_rebase` looked at last
        self._ok = {}           # id(slots) -> (slots, mask of those the scene file keeps or None: all)
        self._looked = None     # (the model's generation, {id: kept handle} flushed) at `_doc`'s last look
        self._units = {}        # id(settle_info slots) -> (slots, `_slot_units`): the last few versions'
        self._writes, self._wus = set(), []   # datablocks the owed / logged versions have slots of, their units
        self._wkeys = {}        # datablock -> the record keys those units write (`_writes_attr`; with `_wus`)
        self._segs = {}         # id(a unit's slots) -> (slots, the record keys they are under) (`_hook`)
        self.settled = None     # (frame, version, mark) of the last whole frame change taken
        self.stood = model.mark()   # the model's mark when frame changes were last taken (`update` looks after it)
        self.box_of = self.curve_boxes = self.armature_boxes = self.texspace = self.dimensions = None   # the
        #                                                                   bounds' rules (scn_native's)
        self.matrix_local = None    # an OBJECT child's stored matrix_local from the stored worlds (scn_native's)
        self.posed = {}             # {armature: (rig scene, frame)} of the frame change its stored pose is from (`_pay`)
        self.node_tree_values = None   # materials' node-tree slots into their `lit` records (scn_native's)
        self.unevaluated = set()    # objects changed since the last frame change that evaluated their values
        self.stale = None           # objects whose stored animated values the loaded file's frame does not give
        self._load_frame = (model._doc.get("scene") or {}).get("frame_current")   # (`_load_mark`)
        self.owed_mark = model.mark()   # the model's mark when the last frame change was owed (`owe`'s "exit"; a
        #                                 scene read is Blender's evaluated state: nothing changed since)
        self._sent = None       # what the evaluator's scene holds beyond records (`_patch`): curve count, in_scene, anim
        self.counts = {"takes": 0, "evals": 0, "parts": 0, "pays": 0, "whole": 0, "stored": 0, "load": 0}
        self.times["stand"] = 0.0

    # ------------------------------------------------------------------------------------------------- the scene
    def _doc(self, own=False):
        """The model's document as the evaluator reads it, and with `own` the written curves [(index, Own)]. Costs
        what changed since the last look (`_looked`): a kept array is flushed when first seen or when its record was
        written since (an in-place write marks it: `Scene.generation`), an action's frame range recomputed when it
        or one of its written curves changed since; everything again after a change that may touch any record."""
        m = self.m
        g = m.generation                           # in-place writes found and logged before the log is read
        last = self._looked
        changed = None if last is None or m._all_gen > last[0] else {id(x) for x, _ in m._recent(m._log, last[0])}
        seen = {} if changed is None else last[1]
        flushed = {}
        for h in list(m._kept):
            if seen.get(id(h)) is not h or id(h._rec) in changed:
                h._flush()
            flushed[id(h)] = h
        m._resolve_targets()
        doc = m._doc
        in_scene = m._scene_names()
        for r in doc["objects"]:
            r["in_scene"] = r["name"] in in_scene
        if m._own:
            fm = m._fc_map()                       # (curve record id -> index: the model's, kept as it grows)
            F = doc["fcurves"]
            if changed is None:
                mine = {fm[k] for k in m._own if k in fm}
            else:
                mine = {i for i in (fm.get(k) for k in changed) if i is not None and id(F[i]) in m._own}
            for a in doc["actions"]:
                if not a["use_frame_range"] and (not mine.isdisjoint(a["fcurves"])
                                                 or (changed is not None and id(a) in changed
                                                     and any(id(F[i]) in m._own for i in a["fcurves"]))):
                    a["frame_range"] = [num_out(x) for x in m._key_range(a)]
        self._looked = (g, flushed)
        if not own:
            return doc, None
        fm = m._fc_map() if m._own else {}
        return doc, sorted(((fm[k], o) for k, o in m._own.items() if k in fm), key=lambda x: x[0])

    def scene(self):
        """A rig.Scene of the model as it stands."""
        self.times["syncs"] += 1
        m = self.m
        if self.rs is not None:
            if m.generation == self.mark:
                return self.rs
            keys = m.keys_changed_since(self.mark)       # None: more than existing curves' keys changed
            if keys is not None:
                self._set_keys(sorted(keys))
                self.mark = m.mark()
                return self.rs
            if PATCH and self._patch():
                return self.rs
        self._open()
        return self.rs

    def _open(self):
        t0 = time.perf_counter()
        doc, own = self._doc(own=True)
        m = self.m
        K = m._keys
        n0, m0 = K["key_frame"].shape[0], K["key_ext_f32"].shape[0]
        self.rs = None
        self.samplers = {}
        self.buf = None                            # (the old one stays with the versions that use it)
        if own:
            self._room(n0, m0, sum(len(o) for _, o in own), sum(len(o) for _, o in own))
            self.used = (n0, m0)
            ranges = self._append(own)
        else:
            self.used, ranges = None, {}
        F = doc["fcurves"]
        Fout = list(F)
        for i, (s, c, e) in ranges.items():
            Fout[i] = dict(F[i], keys=[s, c], ext=e)
        n, mm = self.used if self.used is not None else (n0, m0)
        arrays = {k: dict(v) for k, v in doc["arrays"].items()}
        for k in ("key_frame", "key_value", "key_interp"):
            arrays[k]["shape"] = [n]
        arrays["key_ext_f32"]["shape"] = [mm, 7]
        arrays["key_ext_u8"]["shape"] = [mm, 3]
        text = json.dumps(dict(doc, fcurves=Fout, arrays=arrays), ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
        t1 = time.perf_counter()
        self.times["json"] += t1 - t0
        keys = {k: K[k] for k in ARRAYS} if self.used is None else self._views()
        self.rs = rig.open_parts(text, keys, m.path or "")
        self.mark = m.mark()
        self.times["open"] += time.perf_counter() - t1
        self.times["opens"] += 1
        self._sent = self._holds(doc, {_anim_key(a) for a in doc["anim"]})
        self._scene_kept = _scene_of(doc["scene"], True)

    def _holds(self, doc, anim):
        """What the evaluator's scene holds beyond the model's marks (`_patch` compares): the curve count, the
        objects' in_scene, the animation owners, every datablock's name by kind, the read key arrays' shapes."""
        m, K = self.m, self.m._keys
        return {"nfc": len(doc["fcurves"]), "in_scene": {r["name"]: r["in_scene"] for r in doc["objects"]},
                "data": {r["name"]: r["data"] for r in doc["objects"]},
                "anim": anim, "names": {k: {r["name"] for r in doc.get(k, ())} for k in PATCH_KINDS},
                "K": (K["key_frame"].shape[0], K["key_ext_f32"].shape[0])}

    def _patch(self):
        """What changed since the evaluator's mark, handed over as a patch of its scene (`rig.Scene.patch`: the
        records changed or made, the curves written or made, their keys appended to the buffer), not the whole text.
        False when it cannot (a rename, a remove, a merge: reopened)."""
        m = self.m
        ch = m.changes_since(self.mark)
        merged = self.merge is not None and self.merge[0] == self.mark and m._all_gen <= self.merge[1]
        if (ch["all"] and not merged) or ch["removed"] or getattr(self, "_sent", None) is None:
            return False
        K = m._keys
        sent = self._sent
        grown = sent["K"] != (K["key_frame"].shape[0], K["key_ext_f32"].shape[0])
        if grown and not merged:                   # read keys moved some other way: reopened
            return False
        t0 = time.perf_counter()
        doc, _ = self._doc()
        F = doc["fcurves"]
        docs = {k: {r["name"]: r for r in doc.get(k, ())} for k in PATCH_KINDS}   # (the document's lists: a part
        #                                                                          merged is not in `_by` yet)
        recs, scene, owners = {}, merged, set()     # a merge links into collections that are not marked
        for kind, name in ch["records"]:
            if kind == "scenes":
                scene = True
                owners.add((kind, name))          # its own animation (breathe's `mk_breathe` keys) goes too
                continue
            if kind not in PATCH_KINDS:
                return False
            r = docs[kind].get(name)
            if r is None:
                return False
            recs.setdefault(kind, {})[name] = r
            owners.add((kind, name))
        for kind in PATCH_KINDS:                   # datablocks made without a mark of their own (a part merged)
            by, had = docs[kind], sent["names"][kind]
            if len(by) != len(had) or any(n not in had for n in by):
                if any(n not in by for n in had):
                    return False
                for name in by.keys() - had:
                    recs.setdefault(kind, {})[name] = by[name]
                    owners.add((kind, name))
        if scene or "collections" in recs:        # links changed: every collection (a parent's `children`, the
            recs["collections"] = dict(docs["collections"])     # scene's own collection: not marked themselves)
        for r in doc["objects"]:                   # an object whose collection links changed
            if sent["in_scene"].get(r["name"]) != r["in_scene"]:
                recs.setdefault("objects", {})[r["name"]] = r
                owners.add(("objects", r["name"]))
        marked = ch["records"]
        for r in list(recs.get("objects", {}).values()):   # with its data and shape keys (the evaluator keeps
            kind = DATA_KIND.get(r["type"])                # only what objects in the scene use)
            d = docs[kind].get(r["data"]) if kind and r["data"] else None
            if d is not None and kind == "armatures" and (kind, r["data"]) not in marked and r["in_scene"] \
                    and sent["in_scene"].get(r["name"]) and sent["data"].get(r["name"]) == r["data"]:
                continue                       # an armature's own writes are marked: the evaluator holds this one
            if d is not None:
                recs.setdefault(kind, {})[r["data"]] = d
                owners.add((kind, r["data"]))
                sk = d.get("shape_keys") if kind == "meshes" else None
                k = docs["shape_keys"].get(sk) if sk else None
                if k is not None:
                    recs.setdefault("shape_keys", {})[sk] = k
                    owners.add(("shape_keys", sk))
        idx = sorted(ch["keys"] | ch["fcurves_new"] | set(range(sent["nfc"], len(F))))
        if idx:
            mine = set(idx)
            for a in doc["actions"]:
                if not mine.isdisjoint(a["fcurves"]):
                    recs.setdefault("actions", {})[a["name"]] = a
        anim = [a for a in doc["anim"] if (a["owner"]["collection"], a["owner"]["name"]) in owners]
        now = {_anim_key(a) for a in doc["anim"]}
        gone = [list(k) for k in sent["anim"] - now]
        own = [(i, m._own[id(F[i])]) for i in idx if id(F[i]) in m._own]
        read = [i for i in idx if grown and i >= sent["nfc"] and id(F[i]) not in m._own
                and F[i]["keys"][0] >= sent["K"][0]] if grown else []   # a merged part's keys, read after the sent
        if own or read or self.used is not None:   # written keys: appended to the buffer handed over
            if self.used is None:
                self.used = sent["K"]
            n, mm = self.used
            more = sum(len(o) for _, o in own) + sum(F[i]["keys"][1] for i in read)
            self._room(n, mm, more, more)
            ranges = self._append(own)
            ranges.update(self._append_read(F, read))
        else:                                      # the read arrays as they are
            ranges = {}
        fcs = [[i, dict(F[i], keys=[ranges[i][0], ranges[i][1]], ext=ranges[i][2]) if i in ranges else F[i]]
               for i in idx]
        order = {k: {n: i for i, n in enumerate(docs[k])} for k in recs}    # appended ones in the model's order
        body = {"records": {k: sorted(v.values(), key=lambda r, o=order[k]: o[r["name"]]) for k, v in recs.items()},
                "removed": [], "anim": anim,
                "anim_removed": gone, "fcurves": fcs}
        if scene:                                  # (marked for its collection or view layers too: the scene record,
            if _scene_of(doc["scene"]) != self._scene_kept:      # MBs of tables, only when it changed; the frame
                body["scene"] = doc["scene"]                     # it stands on is not the evaluator's)
                self._scene_kept = _scene_of(doc["scene"], True)
            body["view_layers"] = doc["view_layers"]
        text = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        t1 = time.perf_counter()
        self.times["json"] += t1 - t0
        try:
            self.rs.patch(text, self._views() if self.used is not None else None)
        except rig.RigError as e:
            self.unsettled[("patch", str(len(self.unsettled)), "refused")] = str(e)
            return False
        self.mark = m.mark()
        self._sent = self._holds(doc, now)
        self.times["patch"] = self.times.get("patch", 0.0) + time.perf_counter() - t1
        self.times["patches"] = self.times.get("patches", 0) + 1
        return True

    def _set_keys(self, curves):
        """Hand over the keys of the existing curves `curves` (indices) written since: appended to the buffer."""
        t0 = time.perf_counter()
        m = self.m
        F = m._doc["fcurves"]
        own = [(i, m._own.get(id(F[i]))) for i in curves]
        if any(o is None for _, o in own):                 # keys written without own arrays: take it all again
            self._open()
            return
        K = m._keys
        if self.used is None:
            n0, m0 = K["key_frame"].shape[0], K["key_ext_f32"].shape[0]
            self.used = (n0, m0)
        n, mm = self.used
        self._room(n, mm, sum(len(o) for _, o in own), sum(len(o) for _, o in own))
        ranges = self._append(own)
        idx = list(ranges)
        recs = [F[i] for i in idx]
        self.rs.set_keys(self._views(), idx, [ranges[i][0] for i in idx], [ranges[i][1] for i in idx],
                         [ranges[i][2] for i in idx], discrete=[bool(r.get("discrete")) for r in recs],
                         integer=[bool(r.get("integer")) for r in recs],
                         extrapolation=[r["extrapolation"] for r in recs])
        self.times["set_keys"] += time.perf_counter() - t0
        self.times["key_updates"] += 1

    def animated(self):
        """{(collection, name, path, index)} of every animated or driven property the model holds."""
        rs = self.scene()
        S = rs.settle_info()["slots"]
        a = getattr(self, "_animated", None)
        if a is None or a[0] is not rs or a[1] != len(S):   # keys written add slots only where a datablock had none
            a = self._animated = (rs, len(S), {(c, n, p, i) for c, n, e, p, i in S if e is None})
        return a[2]

    def _room(self, n, mm, more, xmore):
        """A buffer holding the read keys and room for `more` keys and `xmore` handle rows after row `n` / `mm`
        (a new buffer when it lacks room: the old one stays with the versions that use it)."""
        b = self.buf
        if b is not None and len(b["key_frame"]) >= n + more and len(b["key_ext_f32"]) >= mm + xmore:
            return
        room, xroom = n + 2 * more + 65536, mm + 2 * xmore + 16384
        nb = {"key_frame": np.empty(room, np.float32), "key_value": np.empty(room, np.float32),
              "key_interp": np.empty(room, np.uint8), "key_ext_f32": np.empty((xroom, 7), np.float32),
              "key_ext_u8": np.empty((xroom, 3), np.uint8)}
        src = self.m._keys if b is None else b           # what was handed over stays where it is
        for k in ("key_frame", "key_value", "key_interp"):
            nb[k][:n] = src[k][:n]
        for k in ("key_ext_f32", "key_ext_u8"):
            nb[k][:mm] = src[k][:mm]
        self.buf = nb

    def _append(self, own):
        """The curves' keys appended after `self.used`: {index: (key start, count, handle row start or None)}."""
        b = self.buf
        n, mm = self.used
        out = {}
        for i, o in own:
            c = len(o)
            b["key_frame"][n:n + c] = o.co[:, 0]
            b["key_value"][n:n + c] = o.co[:, 1]
            b["key_interp"][n:n + c] = o.ip
            x = o.ext()
            if x is not None:
                b["key_ext_f32"][mm:mm + c] = x[0]
                b["key_ext_u8"][mm:mm + c] = x[1]
            out[i] = (n, c, None if x is None else mm)
            n += c
            mm += 0 if x is None else c
        self.used = (n, mm)
        return out

    def _append_read(self, F, idx):
        """The read keys of curves `idx` (a part merged after the evaluator's arrays were handed over) appended after
        `self.used`, as `_append`."""
        b, K = self.buf, self.m._keys
        n, mm = self.used
        out = {}
        for i in idx:
            s, c = F[i]["keys"]
            e = F[i].get("ext")
            for k in ("key_frame", "key_value", "key_interp"):
                b[k][n:n + c] = K[k][s:s + c]
            if e is not None:
                for k in ("key_ext_f32", "key_ext_u8"):
                    b[k][mm:mm + c] = K[k][e:e + c]
            out[i] = (n, c, None if e is None else mm)
            n += c
            mm += 0 if e is None else c
        self.used = (n, mm)
        return out

    def merging(self):
        """A part is about to be merged (`scn_native.Scene.part`): the evaluator, when there is one, brought in step
        first, so the merge alone stands between it and the model (`merged`; `_patch` hands it over)."""
        if self.rs is not None:
            self.scene()
            return self.mark
        return None

    def merged(self, before):
        """The part merged since `merging` answered `before`: appended records and keys only."""
        self.merge = (before, self.m.mark()) if before is not None and before == self.mark else None

    def _views(self):
        n, mm = self.used
        b = self.buf
        return {"key_frame": b["key_frame"][:n], "key_value": b["key_value"][:n], "key_interp": b["key_interp"][:n],
                "key_ext_f32": b["key_ext_f32"][:mm], "key_ext_u8": b["key_ext_u8"][:mm]}

    def sampler(self, key, **request):
        """The rig.Sampler of `request` on the current scene (kept by `key` while the scene is not opened again)."""
        rs = self.scene()
        s = self.samplers.get(key)
        if s is None:
            s = self.samplers[key] = rs.sampler(**request)
        return s

    # ------------------------------------------------------------------------------------------- the frame change
    def owe(self, frame, scope=None, walk=None, put=None):
        """A frame change happened on `frame` (`sample`, `goto`, `update`, a model part): the stored values are
        brought to it before anything reads or changes them (`stand`, the model's hook), as the scene was then (its
        version pinned: keys written after it wait for the next one, as in Blender). `scope`: None (every object
        and value), a set of object names (only those, their data and shape keys), ("update", names or None)
        (`view_layer.update()`: matrices and bounds only), ("driven", names) (those objects' matrices and their
        drivers' results, their own animation not evaluated: what depends on an object an update evaluates), or
        ("exit", walk names) (a walk that ended inside Blender's scope.only: the walk's objects and those outside it
        changed since the frame change owed before (written, or keys of their own or their data's curves written):
        their values and matrices; what depends on them: matrices and bounds, its own keyed values kept; nothing
        for the rest). A whole one replaces those owed before it; `put` (a whole one right after a walk inside
        scope.only that ended on its frame: the walk's names): the keyed-hide objects it put back stay shown
        (`_put_back`)."""
        rs = self.scene().pin()
        self._load_mark(rs)
        changed = self.unevaluated | self._changed_objects()    # since each one's last evaluation (Port9's Key.004)
        more = []
        if isinstance(scope, tuple) and scope[0] == "exit":
            keyed = depends(self.m, set(self._hides_of(rs)))      # keyed visibility: evaluated at the exit too
            sc = self.m._doc["scene"]                             # the scene's camera and its markers' cameras:
            cams = {sc.get("camera")} | {mk.get("camera") for mk in sc.get("markers") or ()}   # Blender's depsgraph
            cams = depends(self.m, {c for c in cams if c and c in self._recs()})   # builds them whatever their
            #                                                     visibility: the walk animates them (bed_b/d sim b00)
            d = _Debt(frame, rs, set(scope[1]) | changed | keyed | cams, True, shown=self._put_back(rs, scope[1]))
            # what depends on those evaluated there (the walk, those changed, the keyed hides, what the cameras
            # read): matrices and bounds only (bed_c folds: neon1 follows, crayon1's grow not; bed_a sim: the mesh of
            # an armature keyed since keeps its keyed hide_render and shape keys: an object put back is not animated
            # again; recorded through Blender, ~/mk-scratch/native/nativekeep/cases/StoredH/putback.py: a bone child
            # of the armature a camera follows and that armature's deformed mesh take the walk's last frame, an
            # animated object outside keeps its own)
            rest = self._dependents(d.names) - d.names
            if rest:
                more = [_Debt(frame, rs, rest, False)]
            back, bslots = self._driven_back(scope[1], set(scope[1]) | d.names)
            back -= d.names
            if back:
                more.append(_Debt(frame, rs, back, True, driven=bslots))
        elif isinstance(scope, tuple) and scope[0] == "driven":
            own = self._own(scope[1])
            dv = frozenset(s for s in self._driven() if s[:2] in own)
            if not dv:
                return
            d = _Debt(frame, rs, set(scope[1]), True, driven=dv)
        elif isinstance(scope, tuple):
            d = _Debt(frame, rs, None if scope[1] is None else set(scope[1]), False)
        else:
            d = _Debt(frame, rs, None if scope is None else set(scope), True,
                      shown=self._put_back(rs, put) if put is not None else frozenset())
        self.unevaluated = changed if not d.values or d.driven else set() if d.names is None else changed - d.names
        held = self._walk_debts(rs, walk) if walk is not None else []
        keep = self.debts
        if d.whole:                                # a whole one replaces the rest, but an object a keyed
            keep = []                              # hide_viewport hides on its frame keeps the last one showing it
            hidden = (self._hidden_at(rs, frame, self._hides_of(rs)) if self.debts else set()) - d.shown
            for x in reversed(self.debts):
                if not hidden:
                    break
                hx = self._hides_of(x.rs)
                cand = {n: hx[n] for n in hidden if n in hx and (x.names is None or n in x.names)}
                shown = (set(cand) - self._hidden_at(x.rs, x.frame, cand)) | (x.shown & set(cand))
                if shown:
                    keep.append(_Debt(x.frame, x.rs, shown, x.values, held=True, shown=x.shown & shown))
                    hidden -= shown
            keep.reverse()
        self.debts = keep + held + [d] + more
        u = self._slot_units(rs.settle_info())
        if not self._wus or u is not self._wus[-1]:   # the datablocks whose slots the versions owed write
            self._wus.append(u)
            self._wkeys = {}
            self._writes.update(u)
        self.owed_mark = self.m.mark()
        self.m.before_read = self._hook

    def keyed_objects(self):
        """(the objects whose own, data's or shape keys' curves had keys written or were made since the frame change
        owed before, and those keyed in the file after Blender last evaluated them, not evaluated since; the objects
        depending on those) (`update`: Blender evaluates the first ones' animation and flushes the values; what
        depends on them follows: its matrices, its drivers, not its own animation)."""
        self._load_mark(self.scene())
        keyed = self._changed_objects(keys_only=True) | (self.stale & self.unevaluated)
        return keyed, self._dependents(keyed) - keyed

    def _load_mark(self, rs):
        """Once: the objects whose stored animated values (theirs, their data's, their shape keys') differ from the
        evaluator's on the frame the file was loaded on (keys written after Blender last evaluated them: the
        one-stage form's truck, StagesEarly C8) count as changed since their last evaluation (one settle, one
        `read_values`). A keyed hide_viewport stored False where the frame's key hides the object is not such a
        difference: Blender's scope.only puts back what it hid that way, not animated again (bed_b/d wire: the
        dragonfly's wings after the marionette stage's walk)."""
        if self.stale is not None:
            return
        self.stale = set()
        m, frame = self.m, self._load_frame
        if frame is None:
            return
        S = rs.settle_info()["slots"]
        idx = [j for j, (k, n, e, p, i) in enumerate(S) if e is None and k in KINDS]
        if not idx:
            return
        vals, _ = rs.settle(float(frame))
        self.counts["load"] += 1
        slots = [(S[j][0], S[j][1], S[j][3], S[j][4]) for j in idx]
        ev = np.asarray(vals)[idx].astype(np.float32)
        st = np.asarray(m.read_values(slots), np.float64).astype(np.float32)
        bad = ~np.isnan(st) & ~np.isnan(ev) & (ev != st)
        bad &= ~np.array([s[0] == "objects" and s[2] == "hide_viewport" for s in slots]) | (st != 0)
        owners = {slots[j][:2] for j in np.flatnonzero(bad)}
        for r in m._doc["objects"] if owners else ():
            kind = DATA_KIND.get(r["type"])
            if ("objects", r["name"]) in owners or (kind and r["data"] and (kind, r["data"]) in owners):
                self.stale.add(r["name"])
            elif kind == "meshes" and r["data"]:
                sk = (m.meshes._by.get(r["data"]) or {}).get("shape_keys")
                if sk and ("shape_keys", sk) in owners:
                    self.stale.add(r["name"])
        self.unevaluated |= self.stale

    def _dependents(self, names):
        """`names` and every object whose evaluation depends on one of them (parents, constraint and modifier
        targets, driver variables on it, its data, its shape keys: `depends`'s rule), transitively."""
        out = set(names)
        if not out:
            return out
        rev = self._graph()
        todo = list(out)
        while todo:
            for n in rev.get(todo.pop(), ()):
                if n not in out:
                    out.add(n)
                    todo.append(n)
        return out

    def _graph(self):
        """{object: the objects that depend on it directly} (`depends`'s edges), kept while only keys change, and
        updated row by row while only object records change (SimSpeed: rebuilt whole, 3 s of a sim)."""
        m = self.m
        now = m.mark()
        g = getattr(self, "_g", None)                 # (mark, {object: its direct deps}, {object: dependents})
        if g is not None and g[0] != now:
            if m.keys_changed_since(g[0]) is not None:
                g = (now, g[1], g[2])
            else:
                ch = m.changes_since(g[0])
                if ch["all"] or ch["removed"] or any(k != "objects" for k, _ in ch["records"]):
                    g = None
                else:
                    g = self._regraph(now, g[1], g[2], {n for _, n in ch["records"]})
        if g is None:
            g = self._regraph(now, {}, {}, None)
        self._g = g
        return g[2]

    def _regraph(self, now, fwd, rev, names):
        """The graph's rows of `names` (None: all) made again from the records."""
        doc = self.m._doc
        recs = {r["name"]: r for r in doc["objects"]}
        anim = {_anim_key(a): a for a in doc["anim"]}
        for n in recs if names is None else names:
            r = recs.get(n)
            new = {x for x in _direct(self.m, r, anim) if x != n and x in recs} if r is not None else set()
            old = fwd.get(n, set())
            for x in old - new:
                rev.get(x, set()).discard(n)
            for x in new - old:
                rev.setdefault(x, set()).add(n)
            fwd[n] = new
        return (now, fwd, rev)

    def _changed_objects(self, keys_only=False):
        """The objects changed since the frame change owed before: their records written (not `keys_only`), or keys
        of the curves of their own, their data's or their shape keys' animation (actions, NLA strips, drivers)
        written or made."""
        m = self.m
        doc = m._doc
        objs = doc["objects"]
        if self.owed_mark is None:
            return {r["name"] for r in objs}
        if keys_only:
            owners, fcs = set(), m.fcurves_touched_since(self.owed_mark)
        else:
            ch = m.changes_since(self.owed_mark)
            if ch["all"]:
                return {r["name"] for r in objs}
            owners, fcs = set(ch["records"]), ch["keys"] | ch["fcurves_new"]
        if not owners and not fcs:
            return set()
        if fcs:
            acts = {a["name"] for a in doc["actions"] if not fcs.isdisjoint(a["fcurves"])}

            def strips(ss):
                return any(s.get("action") in acts or not fcs.isdisjoint(s.get("fcurves", ())) or
                           strips(s.get("strips", ())) for s in ss)
            for a in doc["anim"]:
                if a["owner"].get("embedded"):
                    continue
                if a.get("action") in acts or any(d["fcurve"] in fcs for d in a["drivers"]) or \
                        any(strips(t["strips"]) for t in a["nla_tracks"]):
                    owners.add((a["owner"]["collection"], a["owner"]["name"]))
        out = set()
        for r in objs:
            if ("objects", r["name"]) in owners:
                out.add(r["name"])
                continue
            kind = DATA_KIND.get(r["type"])
            if kind and r["data"] and (kind, r["data"]) in owners:
                out.add(r["name"])
            elif kind == "meshes" and r["data"]:
                sk = (m.meshes._by.get(r["data"]) or {}).get("shape_keys")
                if sk and ("shape_keys", sk) in owners:
                    out.add(r["name"])
        return out

    def _rebase(self):
        """The scene file's `matrix_basis` of the objects written since the last look (a channel, `rotation_mode`):
        Blender computes it from the channels when it is read (StagesEarly's bed_c wheels)."""
        m = self.m
        now = m.mark()
        mk = self._based
        self._based = now
        if mk == now:
            return
        ch = m.changes_since(mk)
        if ch["all"]:
            return
        recs = m.objects._by
        for kind, name in ch["records"]:
            r = recs.get(name) if kind == "objects" else None
            if r is not None and "matrix_basis" in r.get("props", {}):
                r["props"]["matrix_basis"] = _f32list(basis(r, *_channels(r)))

    def stand(self, who=None, matrices=False):
        """The frame changes owed, written into the stored data: what they write into datablock `who`
        ((collection, name)), or everything (None: `save`, a change the model cannot place); `matrices`: only object
        `who`'s stored matrices (`matrix_world`, `matrix_local`, `matrix_basis`: `world`, `place`). Each value is the
        evaluator's, written once (what a later frame change overwrites is not written)."""
        t0 = time.perf_counter()
        if who is not None and who[0] not in ("objects", "curves") and who not in self._writes:
            return                                 # (an armature's rest data: no frame change writes it; SimSpeed)
        self._rebase()
        self.take()
        if self.log:
            if who is None:
                self.counts["whole"] += 1
                for t in self.log:                 # everything is read: each frame change evaluated whole
                    self._eval(t)
                self._decide_all(self._done)
                self._pay(self._all_units())
                self.log, self.paid, self.paid_m, self.paid_v, self._mat, self._next = [], {}, {}, {}, {}, {}
                self._done = 0
            elif self.paid.get(who, 0) < len(self.log):
                self._pay([who], matrices)
        if who is None:
            self._variables()
        if self.debts or self.log:
            self.m.before_read = self._hook
        else:
            self.m.before_read = None
            self._writes, self._wus, self._wkeys = set(), [], {}
        self.times["stand"] += time.perf_counter() - t0

    def _hook(self, who=None, attr=None):
        """The model's `before_read`: `who` ((collection, name), or None: anything) is about to be read or changed;
        `attr` the key of its record the read is under (None: a change, or not known). A read no logged or owed frame
        change writes (an armature's rest data, an object's `hide_render` when nothing keys it: SimSpeed's and
        StagesMid's reads) takes nothing."""
        if who is not None and attr is not None and not self._writes_attr(who, attr):
            return
        self.stand(who)

    def _writes_attr(self, who, attr):
        """Whether a frame change owed or logged may write `attr` of datablock `who`."""
        if attr in WRITTEN.get(who[0], ()):
            return True
        if who not in self._writes:
            return False
        keys = self._wkeys.get(who)
        if keys is None:
            keys = self._wkeys[who] = set()
            for u in self._wus:
                x = u.get(who)
                if x is not None:
                    c = self._segs.get(id(x[0]))
                    if c is None or c[0] is not x[0]:
                        c = self._segs[id(x[0])] = (x[0], {_read_key(s[2]) for s in x[0]})
                    keys |= c[1]
        return attr in keys

    def take(self):
        """The frame changes owed, taken in Blender's order: each one evaluated once on its frame (`rig.Scene.settle`)
        and logged; what it writes is written when read (`stand`)."""
        if not self.debts:
            return
        debts, self.debts = self.debts, []
        for d in debts:
            key = (d.frame, d.rs.version, self.mark)
            if d.whole and self.settled == key and not d.shown:
                continue
            self._take(d)
            self.settled = key if d.whole else None
        if len(self.log) - self._done > KEEP:      # the older ones decided for every object (whole, vectorised):
            upto = len(self.log) - KEEP - 1         # a read decides an object on KEEP of them at most
            for t in self.log[self._done:upto + 1]:
                self._eval(t)
            self._decide_all(self._done, upto)
            self._done = upto + 1
        self.stood = self.m.mark()

    def _take(self, d):
        self.counts["takes"] += 1
        rs, names = d.rs, d.names
        info = rs.settle_info()
        own = None if names is None else self._own(names)
        onames = info["objects"]
        p = self._pos
        if p is None or p[0] is not onames:
            p = self._pos = (onames, {nm: i for i, nm in enumerate(onames)})
        if d.whole:                                # every object's bounds are this one's from now on
            for t in self.log:
                t.rs = None
        self.log.append(_Taken(d.frame, rs, names, own, self._slot_units(info) if d.values else None, p[1],
                               d.shown, d.driven))

    def _own(self, names):
        """The datablocks of objects `names`: theirs, their data, their meshes' shape keys ((collection, name))."""
        m, by = self.m, self._recs()
        own = {("objects", n) for n in names}
        for n in names:
            r = by.get(n)
            kind = DATA_KIND.get(r["type"]) if r is not None else None
            if kind and r["data"]:
                own.add((kind, r["data"]))
                if kind == "meshes":
                    sk = (m.meshes._by.get(r["data"]) or {}).get("shape_keys")
                    if sk:
                        own.add(("shape_keys", sk))
        return own

    def _eval(self, t, objects=(), slots=None):
        """Frame change `t` evaluated where it is read: the world matrices of `objects` (indices) and the values of
        `slots` (indices), by `rig.Scene.settle_part` (only what they depend on); all of it (`settle`) without
        either. What is evaluated stays (the evaluator's bits)."""
        if t.got_w is None:
            return
        if not len(objects) and slots is None:
            vals, W = t.ev.settle(float(t.frame))
            t.vals, t.W, t.got_s, t.got_w = vals, W, None, None
            self.counts["evals"] += 1
            if t.shown:
                self._reshow(t)
            return
        if t.vals is None:
            info = t.ev.settle_info()
            t.vals = np.zeros(len(info["slots"]), np.float64)
            t.W = np.zeros((len(info["objects"]), 4, 4), np.float64)
            t.got_s = np.zeros(len(t.vals), bool)
            t.got_w = np.zeros(len(t.W), bool)
        o = [i for i in objects if not t.got_w[i]]
        s = np.zeros(0, np.intp) if slots is None else slots[~t.got_s[slots]]
        if o or len(s):
            t.ev.settle_part(float(t.frame), o, s, t.vals, t.W)
            t.got_w[o] = True
            t.got_s[s] = True
            self.counts["parts"] += 1
            if t.shown and o:
                self._reshow(t, o)

    def _reshow(self, t, objects=None):
        """The world matrices of frame change `t`'s `shown` objects (of `objects`, indices; None: all) that their
        keyed hide_viewport hides on its frame: the evaluator keeps such an object's last shown matrix; Blender's
        update after scope.only put it back evaluates it from its parent's evaluated matrix and its channels as the
        frame change wrote them (drivers' results included) (an OBJECT parent or none)."""
        hides, recs, chs = self._hides_of(t.ev), self._recs(), self._chan_slots(t.ev)
        for n in t.shown:
            i, j, r = t.pos.get(n), hides.get(n), recs.get(n)
            if i is None or j is None or r is None or (objects is not None and i not in objects):
                continue
            p = r["parent"]
            pi = t.pos.get(p) if p else None
            if p and (pi is None or r["parent_type"] != "OBJECT"):
                continue
            ch = chs.get(n, {})
            self._eval(t, () if pi is None else (pi,), np.array([j, *ch.values()], np.intp))
            if not t.vals[j]:
                continue
            chans = _channels(r)
            for v, x, s in _chan_cells(r, chans, ch):
                v[x] = t.vals[s]
            t.W[i] = self._placed(t, r, chans, pi)

    def _unanimated(self, t, name, r, W, pi, k=None):
        """Object `name`'s world matrix `W` (record `r`) as matrices-only frame change `t` leaves it (the update
        after scope.only put the walk's dependents back): Blender evaluates its matrix from its stored channels, not
        animated again, and its parent's matrix as `t` leaves it (bed_b/d shots: the trailer's wheels, keyed spin,
        stored frame 1's, beside the trailer's frame 120; a parent `t` puts back too by the same rule: its
        unanimated child follows the parent's stored channels, recorded through Blender: putback.py of
        ~/mk-scratch/native/nativekeep/cases/StoredH, bed_h sim's easel boxes). The stored channels: as `t` (the
        log's `k`-th) finds them (`_chans_before`), else the record's. The evaluator's `W` where its animated
        channels are the stored ones and its parent's matrix is the evaluator's (or it has constraints, a parent
        other than an OBJECT's)."""
        p = r["parent"]
        if r.get("constraints") or (p and (pi is None or r["parent_type"] != "OBJECT")):
            return W
        P = None
        if p:
            self._eval(t, (pi,))
            P = t.W[pi]
            rp = self._recs().get(p)
            if rp is not None and t.names is not None and p in t.names:
                gp = rp["parent"]
                P = self._unanimated(t, p, rp, P, t.pos.get(gp) if gp else None, k)
        ch = self._chan_slots(t.ev).get(name)
        chans = _channels(r) if k is None else self._chans_before(name, r, k)
        if ch:
            self._eval(t, (), np.fromiter(ch.values(), np.intp, len(ch)))
            if not all(np.float32(v[x]) == np.float32(t.vals[s]) for v, x, s in _chan_cells(r, chans, ch)):
                return self._placed(t, r, chans, pi, P)
        if P is None or np.array_equal(P, t.W[pi]):
            return W
        return self._placed(t, r, chans, pi, P)

    def _chans_before(self, name, r, k):
        """Object `name`'s channels (`_channels`, record `r`) as the log's `k`-th frame change finds them: the
        animated values of the last one before it that writes them (its evaluated slots), else the record's (every
        value written into the record is of a frame change decided before: `_pay` decides first)."""
        chans = _channels(r)
        u = ("objects", name)
        for j in range(k - 1, -1, -1):
            t = self.log[j]
            if t.units is None or t.driven or u not in t.units or (t.own is not None and u not in t.own) or \
                    name not in t.pos:
                continue
            ch = self._chan_slots(t.ev).get(name)
            if ch:
                self._eval(t, (), np.fromiter(ch.values(), np.intp, len(ch)))
                for v, x, s in _chan_cells(r, chans, ch):
                    v[x] = t.vals[s]
            break
        return chans

    def _chan_slots(self, ev):
        """{object: {(channel path, index): slot}} of version `ev`'s animated or driven object channels."""
        S = ev.settle_info()["slots"]
        c = self._chs
        if c is None or c[0] is not S:
            ch = {}
            for j, (k, n, e, p, x) in enumerate(S):
                if k == "objects" and e is None and p in _CHANNELS:
                    ch.setdefault(n, {})[(p, x)] = j
            c = self._chs = (S, ch)
        return c[1]

    @staticmethod
    def _placed(t, r, chans, pi, P=None):
        """Object record `r`'s world matrix [4, 4] from channels `chans` (`_channels`) and, its parent's index `pi`
        in frame change `t` (None: none), its parent's matrix `P` (None: its evaluated one): Blender's float32
        products."""
        from .scn_native import _mul_f32
        B = basis(r, *chans)
        if pi is None:
            return B
        return _mul_f32(_mul_f32(t.W[pi] if P is None else P,
                                 np.array(r["matrix_parent_inverse"], np.float32).reshape(4, 4)), B)

    def _decide_all(self, start=0, upto=None):
        """`_decide` for every object on the logged frame changes `start`..`upto` (each evaluated whole; those
        before `start` decided for every object), a frame change at a time: the same decisions, vectorised."""
        recs, pend, nxt = self._recs(), self._mat, self._next
        for k in range(start, len(self.log) if upto is None else upto + 1):
            t = self.log[k]
            onames = self._pos[0] if self._pos[1] is t.pos else list(t.pos)
            N = len(onames)
            Wf = t.W.reshape(N, 16).astype(np.float32)
            base = np.zeros((N, 16), np.float32)
            has = np.zeros(N, bool)
            inrec = np.zeros(N, bool)
            done = np.zeros(N, bool)
            dmov = np.zeros(N, bool)
            pidx = np.full(N, -1, np.intp)
            for i, nm in enumerate(onames):
                r = recs.get(nm)
                if r is None:
                    continue
                inrec[i] = True
                if nxt.get(nm, 0) > k:
                    done[i], dmov[i] = True, t.moved[nm]
                else:
                    pm = pend.get(nm)
                    if pm is None:
                        pm = r.get("matrix_world")
                    if pm is not None:
                        base[i] = pm
                        has[i] = True
                p = r["parent"]
                if p and p in recs:
                    pidx[i] = t.pos.get(p, -1)
            if t.units is None or t.driven:              # a matrices-only one leaves `_unanimated`'s matrices
                chs = self._chan_slots(t.ev)
                for nm in (onames if t.names is None else t.names):
                    i, r = t.pos.get(nm), recs.get(nm)
                    if i is None or r is None or done[i] or \
                            not (nm in chs or (t.names is not None and r["parent"] in t.names)):
                        continue
                    p = r["parent"]
                    Wf[i] = np.asarray(self._unanimated(t, nm, r, t.W[i], t.pos.get(p) if p else None, k),
                                       np.float32).ravel()
            diff = (Wf != base) & ~(np.isnan(Wf) & np.isnan(base))      # NaN stored as "nan": the same
            moved = np.where(done, dmov, inrec & (~has | diff.any(1)))
            rew = moved | ((pidx >= 0) & moved[np.maximum(pidx, 0)])
            for nm, j in self._hide_slots(t).items():      # hidden on its frame: not evaluated, keeps what it had
                i = t.pos.get(nm)
                if i is not None and t.vals[j] and nm not in t.shown:
                    moved[i] = rew[i] = False
            names = t.names
            for i, nm in enumerate(onames):
                if done[i] or nxt.get(nm, 0) != k:
                    continue
                t.moved[nm] = bool(moved[i])
                t.wrote[nm] = w = bool(rew[i]) and inrec[i] and (names is None or nm in names)
                if w:
                    pend[nm] = Wf[i]
                nxt[nm] = k + 1
            for nm in recs:                        # objects this frame change does not hold
                if nxt.get(nm, 0) == k and nm not in t.pos:
                    t.moved[nm] = t.wrote[nm] = False
                    nxt[nm] = k + 1

    def _hides_of(self, rs):
        """{object: its `hide_viewport` slot} in version `rs`: the objects a keyed hide_viewport hides on some
        frames (Blender does not evaluate an object on a frame it is hidden: it keeps what it had)."""
        S = rs.settle_info()["slots"]
        c = self._hides
        if c is None or c[0] is not S:
            c = self._hides = (S, {n: j for j, (k, n, e, p, _) in enumerate(S)
                                   if k == "objects" and e is None and p == "hide_viewport"})
        return c[1]

    def _hidden_at(self, rs, frame, hides):
        """Which of `hides` ({object: its hide_viewport slot}) version `rs` hides on `frame`."""
        if not hides:
            return set()
        info = rs.settle_info()
        vals = np.zeros(len(info["slots"]))
        want = np.asarray(list(hides.values()), np.intp)
        rs.settle_part(float(frame), [], want, vals, np.zeros((len(info["objects"]), 4, 4)))
        self.counts["parts"] += 1
        return {n for n, j in hides.items() if vals[j]}

    def _variables(self):
        """Each SINGLE_PROP driver variable's `targets[0].value` as the scene file has it: the value its target's
        path resolves to in the stored data (the dumper's `path_resolve` on the originals), read once the frame
        changes are written; a driver an object hidden on the frame does not run reads its target all the same
        (StagesEarly's bed_d wings). A path the model does not resolve keeps its value."""
        from .model import ID_KIND
        slots, tgs = [], []
        for a in self.m._doc["anim"]:
            for d in a["drivers"]:
                for v in d["variables"]:
                    tg = v.get("targets") or ()
                    if v.get("type") != "SINGLE_PROP" or not tg or "value" not in tg[0]:
                        continue
                    i = tg[0].get("id")
                    kind = (ID_KIND.get(i.get("id_type")) or ("scenes" if i.get("id_type") == "SCENE" else None)) \
                        if isinstance(i, dict) else None
                    if kind and i.get("name") and tg[0].get("data_path"):
                        slots.append((kind, i["name"], tg[0]["data_path"], 0))
                        tgs.append(tg[0])
        if slots:
            vals = iter(self.m.read_values([s for s in slots if s[0] != "scenes"]))
            for s, tg in zip(slots, tgs):
                x = self._scene_value(s) if s[0] == "scenes" else next(vals)
                if not np.isnan(x):
                    tg["value"] = float(x)

    def _scene_value(self, slot):
        """The stored value of the scene's ID property `slot` (("scenes", name, '["key"]', index)) as float, NaN
        where the scene file has none (another scene, another path, not a number)."""
        doc = self.m._doc["scene"]
        mt = _CUSTOM.match(slot[2])
        if slot[1] != doc["name"] or mt is None:
            return np.nan
        v = doc.get("custom", {}).get(mt[1])
        if isinstance(v, list):
            v = v[slot[3]] if slot[3] < len(v) else None
        return float(v) if isinstance(v, (int, float)) else np.nan

    def _hide_slots(self, t):
        """{object: its `hide_viewport` slot} of frame change `t`'s objects a keyed hide_viewport leaves out of the
        evaluation on the frames it hides them: those no evaluated object needs (`_needed`)."""
        h = self._hides_of(t.ev)
        if not h:
            return h
        g = self.m.mark()
        c = self._kept
        if c is None or c[0] != g or c[1] is not h:
            need = self._needed(h, g)
            c = self._kept = (g, h, {n: j for n, j in h.items() if n not in need} if need else h)
        return c[2]

    def _needed(self, keyed, now):
        """The objects of `keyed` (a keyed hide_viewport) that an evaluated object needs (`now`: the model's mark):
        Blender evaluates such an object on a frame its key hides it all the same (recorded through Blender: a hidden
        parent of a shown object takes its parent's move, a hidden object nothing shown reads keeps its stored
        matrix). The evaluator's rule (`mkr-rig`'s depsgraph flags): evaluated are the objects in the scene, shown in
        viewports (their own hide_viewport, a collection's, not excluded from the view layer) and not keyed so, and
        what an evaluated object reads: its parent, its constraints' and its pose bones' constraints' targets, the
        objects its own drivers' transform variables read; a driver on other data needs its transform targets.
        Asked from each of `keyed` upwards over what needs it, on rows kept in step (`_need_rows`): a stage that
        writes between its frame changes pays for what it wrote, not for a walk of every bone's constraints."""
        rev, free = self._need_rows(now)
        doc, recs = self.m._doc, self._recs()
        enabled = None
        out = set()
        for x in keyed:
            hit = x in free
            seen, todo = {x}, [] if hit else [x]
            while todo and not hit:
                for y in rev.get(todo.pop(), ()):
                    r = recs.get(y)
                    if y in seen or r is None or not r.get("in_scene", True):
                        continue                     # outside the scene: nothing evaluates it, so it needs nothing
                    seen.add(y)
                    if y in free:
                        hit = True
                    elif y not in keyed and not r.get("hide_viewport"):
                        if enabled is None:
                            enabled = _enabled(doc)
                        hit = any(c in enabled for c in r.get("collections") or ())
                    if hit:
                        break
                    todo.append(y)                   # evaluated only if something evaluated needs it in turn
            if hit:
                out.add(x)
        return out

    def _need_rows(self, now):
        """`_needed`'s maps at the model's mark `now`: ({object: the objects that need it directly: by their own
        rows (`_need_row`), by their own drivers (`_need_drivers`)}, the objects the drivers of other data read).
        Kept while only keys change; else the rows of the records written since are made again (an object's, an
        animation record's, those of animation records made since), and the maps only where a row differs."""
        m = self.m
        c = self._need
        if c is not None and c[0] == now:
            return c[6], c[7]
        doc, recs = m._doc, self._recs()
        sig = tuple(map(id, doc["anim"]))            # the records are held (`held`): no id is another's meanwhile
        rows = None
        if c is not None and len(c[1]) == len(recs):
            if sig == c[2] and m.keys_changed_since(c[0]) is not None:
                c[0] = now
                return c[6], c[7]
            ch = m.changes_since(c[0])
            if not ch["all"] and not ch["removed"] and sig[:len(c[2])] == c[2]:
                rows, held, own, drv = c[1], c[3], c[4], c[5]
                same = True
                for kind, name in ch["records"]:
                    r = recs.get(name) if kind == "objects" else None
                    if r is not None:
                        new = _need_row(r)
                        if rows.get(name) != new:
                            rows[name], same = new, False
                    for i in own.get((kind, name), ()):
                        new = _need_drivers(held[i])
                        if drv[i] != new:
                            drv[i], same = new, False
                for a in doc["anim"][len(held):]:    # made since
                    own.setdefault((a["owner"]["collection"], a["owner"]["name"]), []).append(len(held))
                    held.append(a)
                    drv.append(_need_drivers(a))
                    same = same and not drv[-1][1]
                if same:
                    c[0], c[2] = now, sig
                    return c[6], c[7]
        if rows is None:
            rows = {n: _need_row(r) for n, r in recs.items()}
            held = list(doc["anim"])
            drv = [_need_drivers(a) for a in held]
            own = {}
            for i, a in enumerate(held):
                own.setdefault((a["owner"]["collection"], a["owner"]["name"]), []).append(i)
        rev, free = {}, set()
        for n, deps in rows.items():
            for x in deps:
                rev.setdefault(x, set()).add(n)
        for owner, tg in drv:
            if owner in rows:
                for x in tg:
                    rev.setdefault(x, set()).add(owner)
            else:
                free.update(tg)
        self._need = [now, rows, sig, held, own, drv, rev, free]
        return rev, free

    def _piece(self, t, u):
        """((slots, indices), values) of what frame change `t` writes into datablock `u`: an object its keyed
        hide_viewport hides on that frame gets its keyed values, not its drivers' results (case `held_rec.py`);
        one it shows (`shown`) its hide_viewport False."""
        sl, ix = t.units[u]
        if t.driven:
            keep = [j for j, s in enumerate(sl) if s in t.driven]
            return (tuple(sl[j] for j in keep), ix[keep]), t.vals
        if u[0] == "objects" and u[1] in t.shown:
            v = t.vals[ix]
            v[[j for j, s in enumerate(sl) if s[2] == "hide_viewport"]] = 0.0
            return (sl, np.arange(len(v))), v
        if u[0] == "objects" and self._hidden(t, u[1]):
            dv = self._driven()
            keep = [j for j, s in enumerate(sl) if s not in dv]
            sl, ix = tuple(sl[j] for j in keep), ix[keep]
        return (sl, ix), t.vals

    def _driven_back(self, keep, now):
        """What the update after a walk ending inside Blender's scope.only runs again of the objects it puts back
        (outside `keep`, the walk's objects and what they depend on; shown before it): their drivers (their own,
        their data's, their shape keys') on the stored values (bed_b sim: the lights reading the scene's
        `mk_breathe`). Those whose variables read only the scene or objects of `now` (evaluated on the walk's last
        frame): the evaluator's results there are Blender's (another target keeps an older value, which the
        driver read already: bed_b shots, crayon1_ribbon's sockets reading crayon1's keyed `grow`). Answers
        (objects, frozenset of their slots)."""
        g = self.m.mark()
        c = getattr(self, "_dvo", None)
        if c is None or c[0] != g:
            doc = self.m._doc
            users = {}
            for r in doc["objects"]:
                users.setdefault(("objects", r["name"]), []).append(r["name"])
                kind = DATA_KIND.get(r["type"])
                if kind and r["data"]:
                    users.setdefault((kind, r["data"]), []).append(r["name"])
                    sk = (self.m.meshes._by.get(r["data"]) or {}).get("shape_keys") if kind == "meshes" else None
                    if sk:
                        users.setdefault(("shape_keys", sk), []).append(r["name"])
            F, out = doc["fcurves"], []
            for a in doc["anim"]:
                o = a["owner"]
                us = users.get((o["collection"], o["name"]))
                if o.get("embedded") or not us:
                    continue
                for d in a["drivers"]:
                    tg = set()
                    for v in d["variables"]:
                        for t in v.get("targets") or ():
                            i = t.get("id")
                            if not isinstance(i, dict) or i.get("id_type") not in ("OBJECT", "SCENE"):
                                tg = None
                                break
                            if i["id_type"] == "OBJECT":
                                tg.add(i.get("name"))
                        if tg is None:
                            break
                    if tg is not None:
                        r = F[d["fcurve"]]
                        out.append(((o["collection"], o["name"], r["data_path"], r["array_index"]), us, tg))
            c = self._dvo = (g, out)
        recs, objs, slots = self._recs(), set(), set()
        for s, us, tg in c[1]:
            if tg <= now:
                ob = [n for n in us if n not in keep and recs[n].get("in_scene", True)
                      and not recs[n].get("hide_viewport")]
                if ob:
                    objs.update(ob)
                    slots.add(s)
        return objs, frozenset(slots)

    def _driven(self):
        """{(collection, name, path, index)} of the driven slots (not embedded), kept while the model's mark stands."""
        g = self.m.mark()
        c = getattr(self, "_dv", None)
        if c is None or c[0] != g:
            c = self._dv = (g, _driven_slots(self.m._doc))
        return c[1]

    def _hidden(self, t, name):
        """Whether object `name` is hidden (its keyed hide_viewport) on frame change `t`'s frame."""
        j = self._hide_slots(t).get(name)
        if j is None or name in t.shown:
            return False
        self._eval(t, (), np.array([j], np.intp))
        return bool(t.vals[j])

    def _put_back(self, rs, keep):
        """The objects a walk inside Blender's scope.only that ends on its last frame (no frame change after it)
        leaves shown: scope.only hid every visible object outside `keep` (the walk's objects and what they depend
        on) and puts each back (hide_viewport False) on leaving, then `view_layer.update()`; there the ones a keyed
        hide_viewport hid are evaluated again, drivers and matrices, their keyed values not (an object made visible
        is not animated again). Those of version `rs`'s keyed-hide objects visible before the walk (bed_b/d shots:
        the dragonfly's wings, hidden on the last frame, stored shown with that frame's wing beat)."""
        return frozenset(n for n in self._hides_of(rs) if n not in keep and not self._stored_hide(n))

    def _stored_hide(self, name):
        """Object `name`'s stored hide_viewport once the frame changes owed and logged are written: the keyed value of
        the last one that writes it (False where it shows it), else the record's."""
        for x in reversed(self.debts):
            if x.values and (x.names is None or name in x.names):
                if name in x.shown:
                    return False
                j = self._hides_of(x.rs).get(name)
                if j is not None:
                    return bool(self._hidden_at(x.rs, x.frame, {name: j}))
        for t in reversed(self.log):
            if t.units is not None and (t.names is None or name in t.names):
                if name in t.shown:
                    return False
                j = self._hides_of(t.ev).get(name)
                if j is not None:
                    self._eval(t, (), np.array([j], np.intp))
                    return bool(t.vals[j])
        r = self._recs().get(name)
        return bool(r is not None and r.get("hide_viewport"))

    def _walk_debts(self, rs, walk):
        """A walk's frame changes (`walk`: (its object names or None: all, its frames in order)) where they matter
        after it: an object a keyed hide_viewport hides at the walk's end keeps what the last walk frame showing it
        left (Blender evaluated it there): a frame change of those objects on that frame ([_Debt], walk order).
        Every keyed-hide object, in the walk or not: its keyed hide_viewport, written on each frame change, shows it
        inside Blender's scope.only too (bed_c ribbons' `other`, outside the walk, shown 16..66, keeps frame 66's
        matrix_world; the later frame change writes its keyed values and matrix_basis follows them: recorded in the
        golden)."""
        _names, frames = walk
        frames = [float(f) for f in frames]
        S = rs.settle_info()["slots"]
        todo = [(n, s) for k, n, e, p, s in S if k == "objects" and e is None and p == "hide_viewport"]
        if not todo or not frames:
            return []
        # every walk frame's keyed hides in one sample (the evaluator's slots, as a frame change writes them); an
        # object's debt is the last frame showing it, unless that is the walk's last
        V = rs.sampler(slots=[("objects", n, "hide_viewport", s) for n, s in todo]).sample(frames)["slots"]
        self.counts["parts"] += 1
        last = {}
        for c, (n, _) in enumerate(todo):
            shown = np.flatnonzero(V[:, c] == 0)
            if len(shown) and shown[-1] < len(frames) - 1:
                last.setdefault(int(shown[-1]), set()).add(n)
        return [_Debt(frames[at], rs, last[at], True, held=True) for at in sorted(last)]

    def _recs(self):
        """{object name: record} of the model's document (kept while its mark stands)."""
        g = self.m.mark()
        c = self._rc
        if c is None or c[0] != g:
            c = self._rc = (g, {r["name"]: r for r in self.m._doc["objects"]})
        return c[1]

    def _decide(self, name, upto):
        """Whether each logged frame change up to `upto` moved object `name` (the world matrix it leaves there, in
        float32 (a matrices-only one's: `_unanimated`), against the one stored before it: Blender's stored bits stay
        where it did not move) and rewrites its stored matrices (moved, or its parent moved; covered by it), in the
        log's order."""
        j = self._next.get(name, 0)
        if j > upto:
            return
        by = self._recs()
        r = by.get(name)
        while j <= upto:
            t = self.log[j]
            i = t.pos.get(name)
            if i is None or r is None or self._hidden(t, name):
                t.moved[name] = t.wrote[name] = False
            else:
                self._eval(t, (i,))
                W = t.W[i]
                if (t.units is None or t.driven) and (t.names is None or name in t.names):
                    p = r["parent"]
                    W = self._unanimated(t, name, r, W, t.pos.get(p) if p else None, j)
                Wf = np.asarray(W).astype(np.float32).ravel()
                pm = self._mat.get(name)
                if pm is None:
                    pm = r.get("matrix_world")
                if pm is None:
                    moved = True
                else:
                    b = np.asarray(pm, np.float32)
                    moved = bool(((Wf != b) & ~(np.isnan(Wf) & np.isnan(b))).any())   # NaN stored as "nan"
                t.moved[name] = moved
                p = r["parent"]
                if not moved and p and p in t.pos and p in by:
                    self._decide(p, j)
                    moved = t.moved[p]
                t.wrote[name] = w = moved and (t.names is None or name in t.names)
                if w:
                    self._mat[name] = Wf
            j += 1
            self._next[name] = j

    def _slot_units(self, info):
        """{datablock: (slots, their indices in `settle`'s values)} of the slots a frame change writes back: every
        animated or driven slot of a datablock (Blender writes driver results into the originals too: SpeedKeep's
        case `driven_rec.py`, node-tree inputs included: a material's node tree's slots are its unit ("materials",
        name), written through `node_tree_values`)."""
        S = info["slots"]
        cache = self._units                        # id(slots) -> (slots, units): the versions in use
        c = cache.get(id(S))
        if c is not None and c[0] is S:
            return c[1]
        c = None
        for x in reversed(cache.values()):         # an equal list, or one this one extends (newest first)
            if len(x[0]) <= len(S) and S[:len(x[0])] == x[0]:
                c = x
                break
        if c is not None and len(c[0]) == len(S):
            self._cache_units(S, c[1])
            return c[1]
        n0 = len(c[0]) if c is not None else 0
        groups = {}                                # (a version deriving its evaluator appends its slots: only
        for j in range(n0, len(S)):                #  those are grouped, the units before them kept)
            coll, name, emb, path, index = S[j]
            if emb is None and (coll in KINDS or coll == "scenes") or emb == "node_tree" and coll == "materials":
                g = groups.setdefault((coll, name), ([], []))
                g[0].append((coll, name, path, index))
                g[1].append(j)
        out = dict(c[1]) if n0 else {}
        for u, (sl, ix) in groups.items():
            old = out.get(u)
            out[u] = (tuple(sl), np.asarray(ix, np.intp)) if old is None else \
                (old[0] + tuple(sl), np.concatenate([old[1], np.asarray(ix, np.intp)]))
        self._cache_units(S, out)
        return out

    def _cache_units(self, S, out):
        cache = self._units
        if len(cache) >= 4:
            del cache[next(iter(cache))]
        cache[id(S)] = (S, out)

    def _all_units(self):
        """Every datablock a logged frame change may write: animated ones, objects (matrices, bounds,
        dimensions), curves (texspace)."""
        out, seen = set(), set()
        for t in self.log:
            if t.units is None:
                continue
            if t.own is not None:
                out.update(u for u in t.units if u in t.own or u[0] == "scenes")
            elif id(t.units) not in seen:          # (a whole one's units, once per settle_info)
                seen.add(id(t.units))
                out.update(t.units)
        for r in self.m._doc["objects"]:
            out.add(("objects", r["name"]))
            if r["type"] == "CURVE" and r["data"]:
                out.add(("curves", r["data"]))
        return out

    def _pay(self, units, matrices=False):
        """Writes what the logged frame changes owe `units`, each datablock as Blender's frame changes left it: the
        values of the frame change its matrices (or a curve's texspace) come from, those, the last values, its
        bounds and dimensions (datablocks do not read each other's stored values here)."""
        m, log = self.m, self.log
        n = len(log)
        pre, anchors, post, boxes, curves, arms, dims = [], [], [], [], {}, {}, []
        recs = self._recs()
        users = None
        for u in units:
            start = self.paid.get(u, 0)
            if start >= n:
                continue
            kind, name = u
            vk = [k for k in range(max(start, self.paid_v.get(u, 0)), n) if log[k].units is not None
                  and u in log[k].units and (log[k].own is None or u in log[k].own or u[0] == "scenes")]
            ka, a = -1, None
            if kind == "objects":
                self._decide(name, n - 1)
                for k in range(n - 1, self.paid_m.get(name, start) - 1, -1):
                    if log[k].wrote[name]:
                        ka, a = k, "m"
                        break
            elif kind == "curves" and not matrices:
                if users is None:
                    users = {}
                    for r in m._doc["objects"]:
                        if r["type"] == "CURVE" and "bound_box" in r["props"] and r.get("in_scene", True):
                            users.setdefault(r["data"], []).append(r["name"])
                us = users.get(name, ())
                for k in range(n - 1, start - 1, -1):
                    t = log[k]
                    if us and any((t.names is None or o in t.names) and o in t.pos for o in us):
                        ka, a = k, "t"
                        break
            if matrices:
                if a is None:
                    continue
                v1 = [k for k in vk if k <= ka]
                if v1:
                    pre += [(u, k) for k in _last_values(log, v1)]
                    self.paid_v[u] = ka + 1           # the values up to it are written (as of it)
                anchors.append((u, a, ka))
                self.paid_m[name] = n
                continue
            if a is not None:
                v1 = [k for k in vk if k <= ka]
                if v1:
                    pre += [(u, k) for k in _last_values(log, v1)]
                anchors.append((u, a, ka))
                if vk and vk[-1] > ka:
                    post += [(u, k) for k in _last_values(log, [k for k in vk if k > ka])]
            elif vk:
                pre += [(u, k) for k in _last_values(log, vk)]
            if kind == "objects":
                r = recs.get(name)
                if r is not None and r["type"] == "ARMATURE":
                    for k in range(n - 1, start - 1, -1):
                        t = log[k]
                        if t.units is not None and not t.driven and (t.names is None or name in t.names) and \
                                name in t.pos and not self._hidden(t, name):
                            self.posed[name] = (t.ev, t.frame)
                            break
                if r is not None and "bound_box" in r["props"]:
                    for k in range(n - 1, start - 1, -1):
                        t = log[k]
                        if (t.names is None or name in t.names) and name in t.pos:   # (its version holds it)
                            if r.get("in_scene", True):
                                if r["type"] == "CURVE":
                                    curves.setdefault(id(t), (t, []))[1].append(name)
                                elif r["type"] == "ARMATURE":
                                    arms.setdefault(id(t), (t, []))[1].append(name)
                                else:
                                    boxes.append((r, k, start))
                            if "dimensions" in r["props"]:
                                dims.append(r)
                            break
                self.paid_m.pop(name, None)
            self.paid_v.pop(u, None)
            self.paid[u] = n
        self.counts["pays"] += 1
        chans = {}                                # objects whose channels a frame change writes: as they stood
        for u, _ in pre + post:
            if u[0] == "objects" and u[1] not in chans:
                r = recs.get(u[1])
                if r is not None and "matrix_basis" in r.get("props", {}):
                    chans[u[1]] = _channels(r)
        need = {}                                 # the values written, evaluated where not yet
        for u, k in pre + post:
            need.setdefault(k, []).append(log[k].units[u][1])
        for k, ix in need.items():
            self._eval(log[k], (), np.concatenate(ix))
        self._store([self._piece(log[k], u) for u, k in pre])
        at_m = {}                                 # channels the stored matrix_basis was made of (`_store_matrices`)
        for u, a, k in anchors:
            if a == "m":
                r = recs.get(u[1])
                if r is not None:
                    t = log[k]
                    p = r["parent"]
                    pi = t.pos.get(p) if p else None
                    if pi is not None:
                        self._eval(t, (pi,))
                    W, P = t.W[t.pos[u[1]]], (t.W[pi] if pi is not None else None)
                    if t.units is None or t.driven:
                        W = self._unanimated(t, u[1], r, W, pi, k)
                    _store_matrices(r, W, P, self.matrix_local)
                    at_m[u[1]] = _channels(r)
                self._mat.pop(u[1], None)
            elif u[1] in m.curves:
                self.texspace(m.curves[u[1]])
        self._store([self._piece(log[k], u) for u, k in post])
        for nm, before in chans.items():          # matrix_basis follows channels a frame change moved, even
            r = recs[nm]                          # where the world matrix stood (Port4's IK goals, bed_c's wheels;
            now = _channels(r)                    # a hidden one's keyed values after its held matrices: bed_c other)
            if now != at_m.get(nm, before):
                r["props"]["matrix_basis"] = _f32list(basis(r, *now))
        for r, k, start in boxes:
            t = self._box_frame(r, k, start)
            if t is None:
                continue
            try:
                box = self.box_of(r, t.frame, t.rs)
            except rig.RigError as e:
                self.unsettled[("objects", r["name"], "bound_box")] = str(e)
                continue
            if box is not None:
                r["props"]["bound_box"] = [float(c) for c in np.asarray(box).ravel()]
        for t, nms in curves.values():
            got, refused = self.curve_boxes(nms, t.frame, t.rs)
            for nm in nms:
                if nm in got and nm not in refused:
                    recs[nm]["props"]["bound_box"] = [float(c) for c in np.asarray(got[nm]).ravel()]
        for t, nms in arms.values():             # one evaluation for every armature of a frame change
            for nm, box in self.armature_boxes(nms, t.frame, t.rs).items():
                recs[nm]["props"]["bound_box"] = [float(c) for c in np.asarray(box).ravel()]
        for r in dims:                            # dimensions: Blender's rule (scn_native's `_dimensions`)
            p = r["props"]
            p["dimensions"] = self.dimensions(p["bound_box"], r["matrix_world"])

    def _box_frame(self, r, k, start):
        """The logged frame change (of `log[start:k + 1]`, the last that covers it) whose evaluation mesh object
        record `r`'s saved box is, or None: its saved box stands. A matrices-only frame change does not animate an
        object's data again: a mesh that deforms by its shape keys alone keeps the geometry of its stored key values,
        so where the frame's values are not the stored ones its box is that of the last frame change that wrote them
        (bed_a sim: a prop's keyed strings, put back after walks on another frame, keep the stored frame's box)."""
        name = r["name"]
        for j in range(k, start - 1, -1):
            t = self.log[j]
            if (t.names is None or name in t.names) and name in t.pos and \
                    ((t.units is not None and not t.driven) or not self._keys_moved(t, r)):
                return t
        return None

    def _keys_moved(self, t, r):
        """Whether mesh object record `r` deforms by its shape keys alone and frame change `t` evaluates one of
        their animated or driven values other than the stored one."""
        if r["type"] != "MESH" or any(md["type"] in DEFORMS for md in r["modifiers"]):
            return False
        key = self.m.meshes[r["data"]]._rec.get("shape_keys")
        S = t.ev.settle_info()["slots"]
        c = self._kss
        if c is None or c[0] is not S:
            ks = {}
            for j, (kd, n, e, p, x) in enumerate(S):
                mt = _KEY_VALUE.match(p) if kd == "shape_keys" and e is None else None
                if mt:
                    ks.setdefault(n, {})[re.sub(r"\\(.)", r"\1", mt[1])] = j
            c = self._kss = (S, ks)
        slots = c[1].get(key) if key else None
        if not slots:
            return False
        self._eval(t, (), np.fromiter(slots.values(), np.intp, len(slots)))
        blocks = next((x["blocks"] for x in self.m._doc["shape_keys"] if x["name"] == key), ())
        return any(b["name"] in slots and np.float32(b["value"]) != np.float32(t.vals[slots[b["name"]]])
                   for b in blocks)

    def _store(self, pieces):
        """Values into the stored data: `pieces` [((slots, indices), values of a whole settle)], one `store_values`
        (slots the scene file does not keep left out)."""
        if not pieces:
            return
        nodes = [p for p in pieces if p[0][0] and p[0][0][0][0] == "materials"]
        if nodes:                                 # (a Sync without the native scene keeps no node trees)
            if self.node_tree_values is not None:
                self._node_values(nodes)
            pieces = [p for p in pieces if not (p[0][0] and p[0][0][0][0] == "materials")]
        scene = [p for p in pieces if p[0][0] and p[0][0][0][0] == "scenes"]
        if scene:
            self._scene_values(scene)
            pieces = [p for p in pieces if not (p[0][0] and p[0][0][0][0] == "scenes")]
        slots, idx = [], []
        for (sl, ix), vals in pieces:
            ok = self._ok.get(id(sl))
            if ok is None or ok[0] is not sl:
                mask = self._storable(sl)
                ok = self._ok[id(sl)] = (sl, None if all(mask) else np.asarray(mask, bool))
            if ok[1] is None:
                slots.extend(sl)
                idx.append(vals[ix])
            else:
                slots.extend(s for s, k in zip(sl, ok[1]) if k)
                idx.append(vals[ix[ok[1]]])
        if slots:
            self.counts["stored"] += len(slots)
            self.m.store_values(slots, np.concatenate(idx).tolist())

    def _scene_values(self, pieces):
        """The scene's animated ID properties (`["key"]`, breathe's `mk_breathe`) into its record's `custom`, as
        Blender's setter stores them (a float in 32 bits, an integer truncated); another scene path is refused
        (`unsettled`)."""
        doc = self.m._doc["scene"]
        custom = doc.setdefault("custom", {})
        for (sl, ix), vals in pieces:
            for s, v in zip(sl, vals[ix]):
                mt = _CUSTOM.match(s[2])
                if s[1] != doc["name"] or mt is None:
                    self.unsettled[s] = "a scene's animated value other than its own ID property"
                    continue
                old = custom.get(mt[1])
                at = old[s[3]] if isinstance(old, list) else old
                new = bool(v) if isinstance(at, bool) else int(v) if isinstance(at, int) else float(np.float32(v))
                if isinstance(old, list):
                    old[s[3]] = new
                else:
                    custom[mt[1]] = new

    def _node_values(self, pieces):
        """Materials' node-tree slots (`nodes["N"].inputs[i].default_value`) into their `lit` records through
        scn_native's `node_tree_values` ([(material, node, input index, float or components)]: a vector input's
        other components as stored); what it refuses, or another path, is recorded in `unsettled`."""
        got = {}
        for (sl, ix), vals in pieces:
            for s, j in zip(sl, ix):
                got.setdefault((s[1], s[2]), {})[s[3]] = float(vals[j])
        hook, self.m.before_read = self.m.before_read, None
        try:
            for (mat, path), comp in got.items():
                mt = _NODE_INPUT.match(path)
                if mt is None:
                    self.unsettled[("materials", mat, path)] = "not a node input's default_value"
                    continue
                node, i = mt[1].replace('\\"', '"').replace("\\\\", "\\"), int(mt[2])
                h = self.m.materials.get(mat)
                tree = (h.lit or {}).get("tree") if h is not None else None
                n = next((x for x in tree["nodes"] if x["name"] == node), None) if tree else None
                cur = n["inputs"][i].get("value") if n is not None and 0 <= i < len(n["inputs"]) else None
                if isinstance(cur, list):
                    v = list(cur)
                    for k, x in comp.items():
                        v[k] = x
                else:
                    v = comp.get(0)
                try:
                    self.node_tree_values([(mat, node, i, v)])
                except NotModelled as e:
                    self.unsettled[("materials", mat, path)] = str(e)
        finally:
            self.m.before_read = hook

    def _storable(self, slots):
        """Which of `slots` the scene file keeps (a bool array; the model's `storable`, each datablock resolved
        once): an animated property it does not keep (an add-on's, e.g. `mmd_root.*`: NotInScene) is neither stored
        nor saved."""
        mask = self.m.storable(slots)
        if not mask.all():
            self.unstored_slots.update(s for s, k in zip(slots, mask) if not k)
        return mask


def depends(model, names):
    """`names` and every object their evaluation depends on (mkmmd.blender.scope.depends' rule, on the records):
    parents, the objects constraints (the object's and its pose bones') and modifiers point at, and the objects the
    drivers on the object, its data and its shape keys read."""
    doc = model._doc
    recs = {r["name"]: r for r in doc["objects"]}
    anim = {_anim_key(a): a for a in doc["anim"]}
    seen, todo = set(), [n for n in names if n is not None]
    while todo:
        n = todo.pop()
        if n in seen or n not in recs:
            continue
        seen.add(n)
        todo += [x for x in _direct(model, recs[n], anim) if x not in seen]
    return seen


def _objects_in(x, out):
    """`out` with the names of the objects record part `x` refers to ({"id_type": "OBJECT", "name"} anywhere in it)."""
    if isinstance(x, dict):
        if x.get("id_type") == "OBJECT" and isinstance(x.get("name"), str) and len(x) == 2:
            out.append(x["name"])
        else:
            for v in x.values():
                _objects_in(v, out)
    elif isinstance(x, list):
        for v in x:
            _objects_in(v, out)
    return out


def _need_row(r):
    """The objects object record `r`'s evaluation needs by `Sync._needed`'s rule: its parent, its constraints' and
    its pose bones' constraints' targets."""
    deps = [r["parent"]] if r["parent"] else []
    for c in r["constraints"]:
        _objects_in(c, deps)
    for b in (r.get("pose") or {}).get("bones", ()):
        for c in b["constraints"]:
            _objects_in(c, deps)
    return tuple(deps)


def _need_drivers(a):
    """Animation record `a` by `Sync._needed`'s rule: (the object it animates, None for other data; the objects its
    drivers' transform variables read)."""
    tg = []
    for d in a["drivers"]:
        for v in d["variables"]:
            for t in (v.get("targets") or ())[:_TRANSFORM_VARS.get(v.get("type"), 0)]:
                i = t.get("id")
                if isinstance(i, dict) and i.get("id_type") == "OBJECT":
                    tg.append(i.get("name"))
    o = a["owner"]
    return (o["name"] if o["collection"] == "objects" and not o.get("embedded") else None, tuple(tg))


def _enabled(doc):
    """The collections of `doc` shown in viewports: the scene's own, and under it those neither hidden nor excluded
    from the view layer."""
    cols = {c["name"]: c for c in doc["collections"]}
    lay = (doc["view_layers"] or [{}])[0].get("layer_collections") or {}
    todo = doc["collections"][:1]
    enabled = {c["name"] for c in todo}
    while todo:
        for ch in todo.pop()["children"]:
            k = cols.get(ch)
            if k is not None and ch not in enabled and not k.get("hide_viewport") and \
                    not (lay.get(ch) or {}).get("exclude"):
                enabled.add(ch)
                todo.append(k)
    return enabled


def _direct(model, r, anim):
    """The objects object record `r`'s evaluation reads directly (`depends`'s edges); `anim` {_anim_key: record}."""
    objs = _objects_in

    def driven(key, out, embedded=None):
        a = anim.get((*key, embedded))
        if a is not None:
            for d in a["drivers"]:
                for v in d["variables"]:
                    for t in v.get("targets", ()):
                        objs(t.get("id"), out)

    more = [r["parent"]] if r["parent"] else []
    for c in r["constraints"]:
        objs(c, more)
    for b in (r.get("pose") or {}).get("bones", ()):
        for c in b["constraints"]:
            objs(c, more)
    for md in r["modifiers"]:
        objs(md, more)
    driven(("objects", r["name"]), more)
    mats = [_ref_name(s.get("material")) for s in r.get("material_slots") or ()]
    kind = DATA_KIND.get(r["type"])
    if kind and r["data"]:
        driven((kind, r["data"]), more)
        data = model._coll(kind)._by.get(r["data"]) or {}
        mats += [_ref_name(x) for x in data.get("materials") or ()]
        if kind == "meshes":
            sk = data.get("shape_keys")
            if sk:
                driven(("shape_keys", sk), more)
    for mt in dict.fromkeys(x for x in mats if x):   # a material's drivers, its node tree's too
        driven(("materials", mt), more)
        driven(("materials", mt), more, "node_tree")
    return more


def _ref_name(x):
    """A datablock reference's name (a record's {"id_type", "name"} or a name)."""
    return x.get("name") if isinstance(x, dict) else x


def _channels(r):
    """An object record's channels (location, its rotation mode's rotation, scale) as stored."""
    mode = r["rotation_mode"]
    rot = r["rotation_quaternion"] if mode == "QUATERNION" else r["rotation_axis_angle"] \
        if mode == "AXIS_ANGLE" else r["rotation_euler"]
    return (list(r["location"]), list(rot), list(r["scale"]))

def _last_values(log, ks):
    """The logged frame changes (indices, in order) whose values of a datablock are written, of those `ks` that
    write it: the last; under a driven-only one (`_Taken.driven`), the last before it that writes all of them."""
    if not log[ks[-1]].driven:
        return ks[-1:]
    b = [k for k in ks if not log[k].driven]
    return [b[-1], ks[-1]] if b else ks[-1:]


def _chan_cells(r, chans, ch):
    """(list, index, slot) of each of `ch`'s slots ({(channel path, index): slot}) in `chans` (`_channels(r)`:
    location, the rotation mode's rotation, scale); a rotation of another mode left out."""
    mode = r["rotation_mode"]
    rp = "rotation_quaternion" if mode == "QUATERNION" else "rotation_axis_angle" if mode == "AXIS_ANGLE" \
        else "rotation_euler"
    loc, rot, scale = chans
    for (path, x), s in ch.items():
        v = loc if path == "location" else scale if path == "scale" else rot if path == rp else None
        if v is not None:
            yield v, x, s



def _driven_slots(doc):
    F = doc["fcurves"]
    out = set()
    for a in doc["anim"]:
        o = a["owner"]
        if o.get("embedded"):
            continue
        for d in a["drivers"]:
            r = F[d["fcurve"]]
            out.add((o["collection"], o["name"], r["data_path"], r["array_index"]))
    return out


def _read_key(path):
    """The key the model's read hook names (`before_read`'s `attr`) for a slot's data path: its first segment,
    "custom" for an ID property, "pose:<key>" / "bones:<key>" under a pose bone / an armature's bone."""
    if path.startswith("["):
        return "custom"
    mt = _SEG.match(path)
    if mt is None:
        return ""
    return f"{mt[1]}:{mt[2]}" if mt[1] else mt[0]


def _scene_of(rec, keep=False):
    """The scene record as the evaluator reads it (the frame it stands on left out); `keep`: a copy of it."""
    out = {k: v for k, v in rec.items() if k != "frame_current"}
    return copy.deepcopy(out) if keep else out


def _anim_key(a):
    o = a["owner"]
    return (o["collection"], o["name"], o.get("embedded"))


def _f32list(M):
    return [num_out(float(x)) for x in np.asarray(M, np.float32).ravel()]


def _store_matrices(r, W, P, local):
    """An object's stored world matrix and the scene file's `matrix_world`, `matrix_local` (an OBJECT child's
    `local(P, W)`: scn_native's rule on the stored worlds, its parent's `P`; a bone child's is
    `matrix_parent_inverse @ matrix_basis`), `matrix_basis` (its channels) beside it, from its evaluated world matrix
    `W` [4, 4] (float64)."""
    new = _f32list(W)
    r["matrix_world"] = new
    p = r.get("props", {})
    if "matrix_world" in p:
        p["matrix_world"] = new
    mode = r["rotation_mode"]
    rot = r["rotation_quaternion"] if mode == "QUATERNION" else r["rotation_axis_angle"] \
        if mode == "AXIS_ANGLE" else r["rotation_euler"]
    B = basis(r, r["location"], rot, r["scale"])
    if "matrix_basis" in p:
        p["matrix_basis"] = _f32list(B)
    if "matrix_local" in p:
        if P is None:
            L = W
        elif r["parent_type"] == "BONE":
            L = np.array(r["matrix_parent_inverse"], np.float64).reshape(4, 4) @ B
        else:
            L = local(np.float32(P), np.float32(W))
        p["matrix_local"] = _f32list(L)


def basis(r, loc, rot, scale):
    """An object's matrix_basis [4, 4] float64 from its channels (deltas included, as Blender's)."""
    from ..scn import xf
    mode = r["rotation_mode"]
    dl = np.asarray(r.get("delta_location", (0, 0, 0)), float)
    ds = np.asarray(r.get("delta_scale", (1, 1, 1)), float)
    if mode == "QUATERNION":
        R = np.array(xf.Quaternion(rot).normalized().to_matrix())
        D = np.array(xf.Quaternion(r.get("delta_rotation_quaternion", (1, 0, 0, 0))).normalized().to_matrix())
    elif mode == "AXIS_ANGLE":                 # (Blender ignores the delta quaternion in this mode: Model's cases)
        R = np.array(xf.Matrix.Rotation(rot[0], 3, xf.Vector(rot[1:4]).normalized()))
        D = np.eye(3)
    else:
        R = np.array(xf.Euler(rot, mode).to_matrix())
        D = np.array(xf.Euler(r.get("delta_rotation_euler", (0, 0, 0)), mode).to_matrix())
    M = np.eye(4)
    M[:3, :3] = (D @ R) * (np.asarray(scale, float) * ds)[None, :]    # the delta on the left (Model's cases)
    M[:3, 3] = np.asarray(loc, float) + dl
    return M
