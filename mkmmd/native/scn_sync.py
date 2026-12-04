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
from .model_rna import num_out

ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
DATA_KIND = {"MESH": "meshes", "CURVE": "curves", "SURFACE": "curves", "FONT": "curves", "CAMERA": "cameras",
             "LIGHT": "lights", "ARMATURE": "armatures"}
KINDS = ("objects", "meshes", "armatures", "curves", "cameras", "lights", "actions", "collections", "shape_keys")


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

    # ------------------------------------------------------------------------------------------------- settle
    def settle(self, frame, rs, scope=None, values=True):
        """Every animated or driven property's value on `frame` and every object's evaluated matrix into the stored
        data (Blender's frame change on the active depsgraph), as the rig scene (version) `rs` evaluates them.
        `scope` (a set of object names, `depends`'s): only those objects, their data and shape keys (a walk that
        ended inside Blender's scope.only)."""
        m = self.m
        info = rs.settle_info()
        vals, W = rs.settle(float(frame))
        own = None
        if scope is not None:
            recs = {r["name"]: r for r in m._doc["objects"]}
            own = {("objects", n) for n in scope}
            for n in scope:
                r = recs.get(n)
                kind = DATA_KIND.get(r["type"]) if r is not None else None
                if kind and r["data"]:
                    own.add((kind, r["data"]))
                    if kind == "meshes":
                        sk = m.meshes[r["data"]]._rec.get("shape_keys")
                        if sk:
                            own.add(("shape_keys", sk))
        slots, keep = [], []
        for j, (coll, name, embedded, path, index) in enumerate(info["slots"]):
            if embedded is None and coll in KINDS and (own is None or (coll, name) in own):
                slots.append((coll, name, path, index))
                keep.append(j)
        if slots and values:
            m.store_values(slots, vals[keep].tolist())
        recs = {r["name"]: r for r in m._doc["objects"]}
        world = dict(zip(info["objects"], W))
        for nm, Wn in world.items():
            r = recs.get(nm)
            if r is not None and (scope is None or nm in scope):
                _store_matrices(r, Wn, world.get(r["parent"]) if r["parent"] else None)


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


def _f32list(M):
    return [num_out(float(x)) for x in np.asarray(M, np.float32).ravel()]


def _store_matrices(r, W, P):
    """An object's stored world matrix and the scene file's `matrix_world`, `matrix_local` (relative to its parent
    object's world matrix `P`; a bone child's is `matrix_parent_inverse @ matrix_basis`: Blender's numbers),
    `matrix_basis` (its channels) beside it, from its evaluated world matrix `W` [4, 4] (float64)."""
    new = _f32list(W)
    if new == r.get("matrix_world"):
        return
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
