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

import json
import time

import numpy as np

from . import rig
from .model_rna import num_out

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
DATA_KIND = {"MESH": "meshes", "CURVE": "curves", "SURFACE": "curves", "FONT": "curves", "CAMERA": "cameras",
             "LIGHT": "lights", "ARMATURE": "armatures"}
KINDS = ("objects", "meshes", "armatures", "curves", "cameras", "lights", "actions", "collections", "shape_keys")
PATCH_KINDS = KINDS + ("materials", "worlds")   # the datablocks a structural patch hands over as records
PATCH = True    # structural changes as patches of the evaluator's scene (`Sync._patch`), not the whole text


class _Debt:
    """A frame change owed (`Sync.owe`): its frame, the rig scene pinned then, `names` (None: every object; else
    the objects evaluated), `values` (False: `update`'s: matrices and bounds only)."""

    __slots__ = ("frame", "rs", "names", "values")

    def __init__(self, frame, rs, names, values):
        self.frame, self.rs, self.names, self.values = frame, rs, names, values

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
    moved, and covered), decided object by object in the log's order (`Sync._decide`)."""

    __slots__ = ("frame", "ev", "rs", "names", "own", "units", "pos", "vals", "W", "got_s", "got_w", "moved",
                 "wrote")

    def __init__(self, frame, rs, names, own, units, pos):
        self.frame, self.ev, self.rs, self.names, self.own, self.units, self.pos = \
            frame, rs, rs, names, own, units, pos
        self.vals = self.W = None
        self.got_s = self.got_w = False
        self.moved, self.wrote = {}, {}



class Sync:
    def __init__(self, model):
        self.m = model
        self.rs = None          # the rig.Scene
        self.mark = None        # the model's mark it stands for
        self.samplers = {}      # request key -> rig.Sampler on self.rs
        self.buf = None         # {array: ndarray with room}: the read keys, then the written curves'
        self.base = None        # (keys, ext rows) of the read arrays at the head of self.buf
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
        self._ok = {}           # id(slots) -> (slots, mask of those the scene file keeps or None: all)
        self._units = None      # (settle_info slots, `_slot_units`) last seen
        self.settled = None     # (frame, version, mark) of the last whole frame change taken
        self.stood = model.mark()   # the model's mark when frame changes were last taken (`update` looks after it)
        self.box_of = self.curve_boxes = self.armature_boxes = self.texspace = self.dimensions = None   # the
        #                                                                   bounds' rules (scn_native's)
        self.matrix_local = None    # an OBJECT child's stored matrix_local from the stored worlds (scn_native's)
        self.unevaluated = set()    # objects changed since the last frame change that evaluated their values
        self.owed_mark = model.mark()   # the model's mark when the last frame change was owed (`owe`'s "exit"; a
        #                                 scene read is Blender's evaluated state: nothing changed since)
        self._sent = None       # what the evaluator's scene holds beyond records (`_patch`): curve count, in_scene, anim
        self.counts = {"takes": 0, "evals": 0, "parts": 0, "pays": 0, "whole": 0, "stored": 0}
        self.times["stand"] = 0.0

    # ------------------------------------------------------------------------------------------------- the scene
    def _doc(self):
        """The model's document as the evaluator reads it, and the written curves [(index, Own)]."""
        m = self.m
        for h in list(m._kept):
            h._flush()
        m._resolve_targets()
        doc = m._doc
        in_scene = m._scene_names()
        for r in doc["objects"]:
            r["in_scene"] = r["name"] in in_scene
        F = doc["fcurves"]
        own = [(i, m._own[id(r)]) for i, r in enumerate(F) if id(r) in m._own]
        if own:
            mine = {i for i, _ in own}
            for a in doc["actions"]:
                if not a["use_frame_range"] and any(i in mine for i in a["fcurves"]):
                    a["frame_range"] = [num_out(x) for x in m._key_range(a)]
        return doc, own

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
        doc, own = self._doc()
        m = self.m
        K = m._keys
        n0, m0 = K["key_frame"].shape[0], K["key_ext_f32"].shape[0]
        self.rs = None
        self.samplers = {}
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

    def _holds(self, doc, anim):
        """What the evaluator's scene holds beyond the model's marks (`_patch` compares): the curve count, the
        objects' in_scene, the animation owners, every datablock's name by kind, the read key arrays' shapes."""
        m, K = self.m, self.m._keys
        return {"nfc": len(doc["fcurves"]), "in_scene": {r["name"]: r["in_scene"] for r in doc["objects"]},
                "anim": anim, "names": {k: {r["name"] for r in doc.get(k, ())} for k in PATCH_KINDS},
                "K": (K["key_frame"].shape[0], K["key_ext_f32"].shape[0])}

    def _patch(self):
        """What changed since the evaluator's mark, handed over as a patch of its scene (`rig.Scene.patch`: the
        records changed or made, the curves written or made, their keys appended to the buffer), not the whole text.
        False when it cannot (a rename, a remove, a merge: reopened)."""
        m = self.m
        ch = m.changes_since(self.mark)
        if ch["all"] or ch["removed"] or getattr(self, "_sent", None) is None:
            return False
        K = m._keys
        sent = self._sent
        if sent["K"] != (K["key_frame"].shape[0], K["key_ext_f32"].shape[0]):    # read keys merged in: reopened
            return False
        t0 = time.perf_counter()
        doc, _ = self._doc()
        F = doc["fcurves"]
        docs = {k: {r["name"]: r for r in doc.get(k, ())} for k in PATCH_KINDS}   # (the document's lists: a part
        #                                                                          merged is not in `_by` yet)
        recs, scene, owners = {}, False, set()
        for kind, name in ch["records"]:
            if kind == "scenes":
                scene = True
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
        for r in list(recs.get("objects", {}).values()):   # with its data and shape keys (the evaluator keeps
            kind = DATA_KIND.get(r["type"])                # only what objects in the scene use)
            d = docs[kind].get(r["data"]) if kind and r["data"] else None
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
                if any(i in mine for i in a["fcurves"]):
                    recs.setdefault("actions", {})[a["name"]] = a
        anim = [a for a in doc["anim"] if (a["owner"]["collection"], a["owner"]["name"]) in owners]
        now = {_anim_key(a) for a in doc["anim"]}
        gone = [list(k) for k in sent["anim"] - now]
        own = [(i, m._own[id(F[i])]) for i in idx if id(F[i]) in m._own]
        if own or self.used is not None:           # written keys: appended to the buffer handed over
            if self.used is None:
                self.used = sent["K"]
            n, mm = self.used
            more = sum(len(o) for _, o in own)
            self._room(n, mm, more, more)
            ranges = self._append(own)
        else:                                      # the read arrays as they are
            ranges = {}
        fcs = [[i, dict(F[i], keys=[ranges[i][0], ranges[i][1]], ext=ranges[i][2]) if i in ranges else F[i]]
               for i in idx]
        body = {"records": {k: list(v.values()) for k, v in recs.items()}, "removed": [], "anim": anim,
                "anim_removed": gone, "fcurves": fcs}
        if scene:
            body["scene"] = doc["scene"]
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
        a = getattr(self, "_animated", None)
        if a is None or a[0] is not rs:                    # keys written do not change what is animated
            info = rs.settle_info()
            a = self._animated = (rs, {(c, n, p, i) for c, n, e, p, i in info["slots"] if e is None})
        return a[1]

    def _room(self, n, mm, more, xmore):
        """A buffer holding the read keys and room for `more` keys and `xmore` handle rows after row `n` / `mm`
        (a new buffer when it lacks room: the old one stays with the versions that use it)."""
        K = self.m._keys
        n0, m0 = K["key_frame"].shape[0], K["key_ext_f32"].shape[0]
        b = self.buf
        if b is not None and self.base == (n0, m0) and len(b["key_frame"]) >= n + more and \
                len(b["key_ext_f32"]) >= mm + xmore:
            return
        room, xroom = n + 2 * more + 65536, mm + 2 * xmore + 16384
        nb = {"key_frame": np.empty(room, np.float32), "key_value": np.empty(room, np.float32),
              "key_interp": np.empty(room, np.uint8), "key_ext_f32": np.empty((xroom, 7), np.float32),
              "key_ext_u8": np.empty((xroom, 3), np.uint8)}
        if b is not None and self.base == (n0, m0):           # what was handed over stays where it is
            for k in ("key_frame", "key_value", "key_interp"):
                nb[k][:n] = b[k][:n]
            for k in ("key_ext_f32", "key_ext_u8"):
                nb[k][:mm] = b[k][:mm]
        else:
            for k in ARRAYS:
                nb[k][:len(K[k])] = K[k]
        self.buf, self.base = nb, (n0, m0)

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
    def owe(self, frame, scope=None):
        """A frame change happened on `frame` (`sample`, `goto`, `update`, a model part): the stored values are
        brought to it before anything reads or changes them (`stand`, the model's hook), as the scene was then (its
        version pinned: keys written after it wait for the next one, as in Blender). `scope`: None (every object
        and value), a set of object names (only those, their data and shape keys), ("update", names or None)
        (`view_layer.update()`: matrices and bounds only), or ("exit", walk names) (a walk that ended inside
        Blender's scope.only: the walk's objects and those outside it changed since the frame change owed before
        (written, or keys of their own or their data's curves written): their values and matrices; nothing for the
        rest). A whole one replaces those owed before it."""
        rs = self.scene().pin()
        changed = self.unevaluated | self._changed_objects()    # since each one's last evaluation (Port9's Key.004)
        more = []
        if isinstance(scope, tuple) and scope[0] == "exit":
            d = _Debt(frame, rs, set(scope[1]) | self._dependents(changed), True)
            rest = self._dependents(set(scope[1])) - d.names     # the walk's dependents: matrices and bounds only
            if rest:                                              # (bed_c folds: neon1 follows, crayon1's grow not)
                more = [_Debt(frame, rs, rest, False)]
        elif isinstance(scope, tuple):
            d = _Debt(frame, rs, None if scope[1] is None else set(scope[1]), False)
        else:
            d = _Debt(frame, rs, None if scope is None else set(scope), True)
        self.unevaluated = changed if not d.values else set() if d.names is None else changed - d.names
        self.debts = [d] if d.whole else self.debts + [d] + more
        self.owed_mark = self.m.mark()
        self.m.before_read = self._hook

    def keyed_objects(self):
        """The objects whose own, data's or shape keys' curves had keys written or were made since the frame change
        owed before (`update`: Blender evaluates their animation and flushes the values)."""
        return self._dependents(self._changed_objects(keys_only=True))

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
        """{object: the objects that depend on it directly} (`depends`'s edges), kept while only keys change."""
        m = self.m
        g = getattr(self, "_g", None)
        if g is not None and g[0] != m.mark():
            g = None if m.keys_changed_since(g[0]) is None else (m.mark(), g[1])
        if g is None:
            doc = m._doc
            recs = {r["name"]: r for r in doc["objects"]}
            anim = {_anim_key(a): a for a in doc["anim"]}
            rev = {}
            for n in recs:
                for x in _direct(m, recs[n], anim):
                    if x != n and x in recs:
                        rev.setdefault(x, set()).add(n)
            g = (m.mark(), rev)
        self._g = g
        return g[1]


    def _changed_objects(self, keys_only=False):
        """The objects changed since the frame change owed before: their records written (not `keys_only`), or keys
        of the curves of their own, their data's or their shape keys' animation (actions, NLA strips, drivers)
        written or made."""
        m = self.m
        doc = m._doc
        objs = doc["objects"]
        if self.owed_mark is None:
            return {r["name"] for r in objs}
        ch = m.changes_since(self.owed_mark)
        if ch["all"] and not keys_only:
            return {r["name"] for r in objs}
        owners = set() if keys_only else set(ch["records"])
        fcs = ch["keys"] | ch["fcurves_new"]
        if not owners and not fcs:
            return set()
        if fcs:
            acts = {a["name"] for a in doc["actions"] if any(i in fcs for i in a["fcurves"])}

            def strips(ss):
                return any(s.get("action") in acts or any(i in fcs for i in s.get("fcurves", ())) or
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

    def stand(self, who=None, matrices=False):
        """The frame changes owed, written into the stored data: what they write into datablock `who`
        ((collection, name)), or everything (None: `save`, a change the model cannot place); `matrices`: only object
        `who`'s stored matrices (`matrix_world`, `matrix_local`, `matrix_basis`: `world`, `place`). Each value is the
        evaluator's, written once (what a later frame change overwrites is not written)."""
        t0 = time.perf_counter()
        self.take()
        if self.log:
            if who is None:
                self.counts["whole"] += 1
                for t in self.log:                 # everything is read: each frame change evaluated whole
                    self._eval(t)
                self._decide_all()
                self._pay(self._all_units())
                self.log, self.paid, self.paid_m, self.paid_v, self._mat, self._next = [], {}, {}, {}, {}, {}
            elif self.paid.get(who, 0) < len(self.log):
                self._pay([who], matrices)
        self.m.before_read = self._hook if (self.debts or self.log) else None
        self.times["stand"] += time.perf_counter() - t0

    def _hook(self, who=None):
        """The model's `before_read`: `who` ((collection, name), or None: anything) is about to be read or changed."""
        self.stand(who)

    def take(self):
        """The frame changes owed, taken in Blender's order: each one evaluated once on its frame (`rig.Scene.settle`)
        and logged; what it writes is written when read (`stand`)."""
        if not self.debts:
            return
        debts, self.debts = self.debts, []
        for d in debts:
            key = (d.frame, d.rs.version, self.mark)
            if d.whole and self.settled == key:
                continue
            self._take(d)
            self.settled = key if d.whole else None
        self.stood = self.m.mark()

    def _take(self, d):
        self.counts["takes"] += 1
        m = self.m
        rs, names = d.rs, d.names
        info = rs.settle_info()
        own = None
        if names is not None:
            by = self._recs()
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
        onames = info["objects"]
        p = self._pos
        if p is None or p[0] is not onames:
            p = self._pos = (onames, {nm: i for i, nm in enumerate(onames)})
        if d.whole:                                # every object's bounds are this one's from now on
            for t in self.log:
                t.rs = None
        self.log.append(_Taken(d.frame, rs, names, own, self._slot_units(info) if d.values else None, p[1]))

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

    def _decide_all(self):
        """`_decide` for every object on every logged frame change (each evaluated whole), a frame change at a
        time: the same decisions, vectorised."""
        recs, pend, nxt = self._recs(), self._mat, self._next
        for k, t in enumerate(self.log):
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
            diff = (Wf != base) & ~(np.isnan(Wf) & np.isnan(base))      # NaN stored as "nan": the same
            moved = np.where(done, dmov, inrec & (~has | diff.any(1)))
            rew = moved | ((pidx >= 0) & moved[np.maximum(pidx, 0)])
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

    def _recs(self):
        """{object name: record} of the model's document (kept while its mark stands)."""
        g = self.m.mark()
        c = self._rc
        if c is None or c[0] != g:
            c = self._rc = (g, {r["name"]: r for r in self.m._doc["objects"]})
        return c[1]

    def _decide(self, name, upto):
        """Whether each logged frame change up to `upto` moved object `name` (its evaluated world matrix in float32
        against the one stored before it: Blender's stored bits stay where it did not move) and rewrites its stored
        matrices (moved, or its parent moved; covered by it), in the log's order."""
        j = self._next.get(name, 0)
        if j > upto:
            return
        by = self._recs()
        r = by.get(name)
        while j <= upto:
            t = self.log[j]
            i = t.pos.get(name)
            if i is None or r is None:
                t.moved[name] = t.wrote[name] = False
            else:
                self._eval(t, (i,))
                Wf = t.W[i].astype(np.float32).ravel()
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
        """{datablock: (slots, their indices in `settle`'s values)} of the slots a frame change writes back: not
        embedded, not a driver's result (Blender's numbers: bed_b's dragonfly wings)."""
        S = info["slots"]
        c = self._units
        if c is not None and (c[0] is S or c[0] == S):
            return c[1]
        driven = _driven_slots(self.m._doc)
        groups = {}
        for j, (coll, name, emb, path, index) in enumerate(S):
            if emb is None and coll in KINDS and (coll, name, path, index) not in driven:
                g = groups.setdefault((coll, name), ([], []))
                g[0].append((coll, name, path, index))
                g[1].append(j)
        out = {u: (tuple(sl), np.asarray(ix, np.intp)) for u, (sl, ix) in groups.items()}
        self._units = (S, out)
        return out

    def _all_units(self):
        """Every datablock a logged frame change may write: animated ones, objects (matrices, bounds,
        dimensions), curves (texspace)."""
        out, seen = set(), set()
        for t in self.log:
            if t.units is not None and (t.own is not None or id(t.units) not in seen):
                seen.add(id(t.units))
                out.update(t.units if t.own is None else (u for u in t.units if u in t.own))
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
                  and u in log[k].units and (log[k].own is None or u in log[k].own)]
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
                    if us and (t.names is None or any(o in t.names for o in us)):
                        ka, a = k, "t"
                        break
            if matrices:
                if a is None:
                    continue
                v1 = [k for k in vk if k <= ka]
                if v1:
                    pre.append((u, v1[-1]))
                    self.paid_v[u] = ka + 1           # the values up to it are written (as of it)
                anchors.append((u, a, ka))
                self.paid_m[name] = n
                continue
            if a is not None:
                v1 = [k for k in vk if k <= ka]
                if v1:
                    pre.append((u, v1[-1]))
                anchors.append((u, a, ka))
                if vk and vk[-1] > ka:
                    post.append((u, vk[-1]))
            elif vk:
                pre.append((u, vk[-1]))
            if kind == "objects":
                r = recs.get(name)
                if r is not None and "bound_box" in r["props"]:
                    for k in range(n - 1, start - 1, -1):
                        t = log[k]
                        if t.names is None or name in t.names:
                            if r.get("in_scene", True):
                                if r["type"] == "CURVE":
                                    curves.setdefault(id(t), (t, []))[1].append(name)
                                elif r["type"] == "ARMATURE":
                                    arms.setdefault(id(t), (t, []))[1].append(name)
                                else:
                                    boxes.append((r, t))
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
        self._store([(log[k].units[u], log[k].vals) for u, k in pre])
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
                    _store_matrices(r, W, P, self.matrix_local)
                self._mat.pop(u[1], None)
            elif u[1] in m.curves:
                self.texspace(m.curves[u[1]])
        self._store([(log[k].units[u], log[k].vals) for u, k in post])
        for nm, before in chans.items():          # matrix_basis follows channels a frame change moved, even
            r = recs[nm]                          # where the world matrix stood (Port4's IK goals, bed_c's wheels)
            now = _channels(r)
            if now != before:
                r["props"]["matrix_basis"] = _f32list(basis(r, *now))
        for r, t in boxes:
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

    def _store(self, pieces):
        """Values into the stored data: `pieces` [((slots, indices), values of a whole settle)], one `store_values`
        (slots the scene file does not keep left out)."""
        if not pieces:
            return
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


def _direct(model, r, anim):
    """The objects object record `r`'s evaluation reads directly (`depends`'s edges); `anim` {_anim_key: record}."""
    def objs(x, out):
        if isinstance(x, dict):
            if x.get("id_type") == "OBJECT" and isinstance(x.get("name"), str) and len(x) == 2:
                out.append(x["name"])
            else:
                for v in x.values():
                    objs(v, out)
        elif isinstance(x, list):
            for v in x:
                objs(v, out)
        return out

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


def _anim_key(a):
    o = a["owner"]
    return (o["collection"], o["name"], o.get("embedded"))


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
