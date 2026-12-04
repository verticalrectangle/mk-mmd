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

`Sync.settle(frame)` is Blender's frame change on the stored data: every animated or driven property gets its value
on `frame` (`rig.Scene.settle`, one call; `model.Scene.store_values`, one call) and every object's stored
`matrix_world` (with the scene file's `matrix_local`, `matrix_basis` beside it) its evaluated one."""

import json
import time

import numpy as np

from . import rig
from .model_rna import NotInScene, num_out

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
DATA_KIND = {"MESH": "meshes", "CURVE": "curves", "SURFACE": "curves", "FONT": "curves", "CAMERA": "cameras",
             "LIGHT": "lights", "ARMATURE": "armatures"}
KINDS = ("objects", "meshes", "armatures", "curves", "cameras", "lights", "actions", "collections", "shape_keys")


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
    """A frame change taken (`Sync.take`): its frame, the pinned rig scene (None once a whole one follows: bounds
    need it), `names` / `own` (the objects / datablocks it covers, None: all), `vals` (`settle`'s slot values, None:
    matrices and bounds only), `units` (`Sync._slot_units`), `mats` {object: (world [4, 4], its parent's or None)}
    of the objects whose stored matrices it rewrites."""

    __slots__ = ("frame", "rs", "names", "own", "vals", "units", "mats")

    def __init__(self, frame, rs, names, own, vals, units, mats):
        self.frame, self.rs, self.names, self.own, self.vals, self.units, self.mats = \
            frame, rs, names, own, vals, units, mats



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
        self._mat = {}          # object name -> the float32 matrix_world the log writes there last
        self._ok = {}           # id(slots) -> (slots, mask of those the scene file keeps or None: all)
        self._units = None      # (settle_info slots, `_slot_units`) last seen
        self.settled = None     # (frame, version, mark) of the last whole frame change taken
        self.stood = model.mark()   # the model's mark when frame changes were last taken (`update` looks after it)
        self.box_of = self.curve_boxes = self.texspace = None   # the bounds' rules (scn_native's)
        self.counts = {"takes": 0, "evals": 0, "pays": 0, "whole": 0, "stored": 0}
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
        if isinstance(scope, tuple) and scope[0] == "exit":
            d = _Debt(frame, rs, set(scope[1]) | self._changed_objects(), True)
        elif isinstance(scope, tuple):
            d = _Debt(frame, rs, None if scope[1] is None else set(scope[1]), False)
        else:
            d = _Debt(frame, rs, None if scope is None else set(scope), True)
        self.debts = [d] if d.whole else self.debts + [d]
        self.owed_mark = self.m.mark()
        self.m.before_read = self._hook

    def _changed_objects(self):
        """The objects changed since the frame change owed before: their records written, or keys of the curves of
        their own, their data's or their shape keys' animation (actions, NLA strips, drivers) written or made."""
        m = self.m
        doc = m._doc
        objs = doc["objects"]
        if self.owed_mark is None:
            return {r["name"] for r in objs}
        ch = m.changes_since(self.owed_mark)
        if ch["all"]:
            return {r["name"] for r in objs}
        owners = {w for w in ch["records"]}
        fcs = ch["keys"] | ch["fcurves_new"]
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
                sk = m.meshes[r["data"]]._rec.get("shape_keys")
                if sk and ("shape_keys", sk) in owners:
                    out.add(r["name"])
        return out
        self.debts = [d] if d.whole else self.debts + [d]
        self.m.before_read = self._hook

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
                self._pay(self._all_units())
                self.log, self.paid, self.paid_m, self.paid_v, self._mat = [], {}, {}, {}, {}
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
        vals, W = rs.settle(float(d.frame))
        self.counts["evals"] += 1
        recs = {r["name"]: r for r in m._doc["objects"]}
        own = None
        if names is not None:
            own = {("objects", n) for n in names}
            for n in names:
                r = recs.get(n)
                kind = DATA_KIND.get(r["type"]) if r is not None else None
                if kind and r["data"]:
                    own.add((kind, r["data"]))
                    if kind == "meshes":
                        sk = m.meshes[r["data"]]._rec.get("shape_keys")
                        if sk:
                            own.add(("shape_keys", sk))
        # the matrices of the objects that moved or whose parent moved (else their stored ones stay: Blender's own
        # last bits), compared with what the frame changes taken before leave stored
        onames = info["objects"]
        N = len(onames)
        Wf = W.reshape(N, 16).astype(np.float32)
        base = np.zeros((N, 16), np.float32)
        has = np.zeros(N, bool)
        inrec = np.zeros(N, bool)
        pidx = np.full(N, -1, np.intp)
        pos = {nm: i for i, nm in enumerate(onames)}
        pend = self._mat
        for i, nm in enumerate(onames):
            r = recs.get(nm)
            if r is None:
                continue
            inrec[i] = True
            pm = pend.get(nm)
            if pm is None:
                pm = r.get("matrix_world")
            if pm is not None:
                base[i] = pm
                has[i] = True
            p = r["parent"]
            if p:
                pidx[i] = pos.get(p, -1)
        diff = (Wf != base) & ~(np.isnan(Wf) & np.isnan(base))      # NaN stored as "nan": the same
        moved = inrec & (~has | diff.any(1))
        rew = inrec & (moved | ((pidx >= 0) & moved[np.maximum(pidx, 0)]))
        mats = {}
        for i in np.flatnonzero(rew):
            nm = onames[i]
            if names is None or nm in names:
                pi = pidx[i]
                mats[nm] = (W[i], W[pi] if pi >= 0 else None)
                pend[nm] = Wf[i]
        if d.whole:                                # every object's bounds are this one's from now on
            for t in self.log:
                t.rs = None
        self.log.append(_Taken(d.frame, rs, names, own, vals if d.values else None,
                               self._slot_units(info) if d.values else None, mats))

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
        pre, anchors, post, boxes, curves, dims = [], [], [], [], {}, []
        recs = {r["name"]: r for r in m._doc["objects"]}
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
                for k in range(n - 1, self.paid_m.get(name, start) - 1, -1):
                    if name in log[k].mats:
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
                                else:
                                    boxes.append((r, t))
                            if "dimensions" in r["props"]:
                                dims.append(r)
                            break
                self.paid_m.pop(name, None)
            self.paid_v.pop(u, None)
            self.paid[u] = n
        self.counts["pays"] += 1
        self._store([(log[k].units[u], log[k].vals) for u, k in pre])
        for u, a, k in anchors:
            if a == "m":
                r = recs.get(u[1])
                if r is not None:
                    W, P = log[k].mats[u[1]]
                    _store_matrices(r, W, P)
                self._mat.pop(u[1], None)
            elif u[1] in m.curves:
                self.texspace(m.curves[u[1]])
        self._store([(log[k].units[u], log[k].vals) for u, k in post])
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
        """Which of `slots` the scene file keeps ([bool]): an animated property it does not keep (an add-on's, e.g.
        `mmd_root.*`: NotInScene) is neither stored nor saved; found once per slot."""
        m = self.m
        W, bad = m._writers, self.unstored_slots
        out = []
        for s in slots:
            if s in bad:
                out.append(False)
                continue
            if s not in W:
                try:
                    W[s] = m._writer(*s)
                except NotInScene:
                    bad.add(s)
                    out.append(False)
                    continue
            out.append(True)
        return out


def depends(model, names):
    """`names` and every object their evaluation depends on (mkmmd.blender.scope.depends' rule, on the records):
    parents, the objects constraints (the object's and its pose bones') and modifiers point at, and the objects the
    drivers on the object, its data and its shape keys read."""
    doc = model._doc
    recs = {r["name"]: r for r in doc["objects"]}
    anim = {(a["owner"]["collection"], a["owner"]["name"]): a for a in doc["anim"] if not a["owner"].get("embedded")}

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

    def driven(key, out):
        a = anim.get(key)
        if a is not None:
            for d in a["drivers"]:
                for v in d["variables"]:
                    for t in v.get("targets", ()):
                        objs(t.get("id"), out)

    seen, todo = set(), [n for n in names if n is not None]
    while todo:
        n = todo.pop()
        if n in seen or n not in recs:
            continue
        seen.add(n)
        r = recs[n]
        more = [r["parent"]] if r["parent"] else []
        for c in r["constraints"]:
            objs(c, more)
        for b in (r.get("pose") or {}).get("bones", ()):
            for c in b["constraints"]:
                objs(c, more)
        for md in r["modifiers"]:
            objs(md, more)
        driven(("objects", n), more)
        kind = DATA_KIND.get(r["type"])
        if kind and r["data"]:
            driven((kind, r["data"]), more)
            if kind == "meshes":
                sk = model.meshes[r["data"]]._rec.get("shape_keys")
                if sk:
                    driven(("shape_keys", sk), more)
        todo += [x for x in more if x not in seen]
    return seen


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


def _store_matrices(r, W, P):
    """An object's stored world matrix and the scene file's `matrix_world`, `matrix_local` (relative to its parent
    object's world matrix `P`; a bone child's is `matrix_parent_inverse @ matrix_basis`: Blender's numbers),
    `matrix_basis` (its channels) beside it, from its evaluated world matrix `W` [4, 4] (float64)."""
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
            L = np.linalg.solve(P, W)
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
