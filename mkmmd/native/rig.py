"""mkr-rig in-process: the scene evaluator and F-curves through its C interface (`mkr/mkr-rig/src/cabi.rs`).

The library is `libmkr_rig.so` (`cargo build --release -p mkr-rig --features cabi`), found by the environment
variable `MK_RIG_LIB`, else in the repository's `mkr/target/release/`. ctypes and numpy only: it loads in Blender's
Python too. Every failure of the library raises `RigError` with its message.

    sc = rig.open("scenes/x")                     # a scene file's folder
    sc = rig.open_parts(json_bytes, keys)         # or the structure's text and the key arrays (borrowed, no copy)
    s = sc.sampler(objects=[...], armatures={"Rig": None}, shape_keys=[...], hide_render=[...], slots=[...])
    out = s.sample(frames)                        # {"objects": [F, N, 4, 4], "bones": {"Rig": [F, B, 4, 4]}, ...}
    sk = sc.skin("Body", mesh_dir)                # a mesh object: sk.positions(frames) [F, V, 3], bound_box, normals
    rig.Bvh(vertices, face_offsets, corner_verts).find_nearest_many(points)   # BVHTree's answers, batched
    rig.recalc_handles_many(key_start, frames, values, left, right, handles)  # FCurve.update()'s handles
    rig.curve_eval(frames, values, interp, at=...)          # one F-curve
    rig.curves_eval(key_start, frames, values, interp, ...) # many, in parallel
"""

from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path

import numpy as np

ABI_VERSION = 1

# Blender's codes (eBezTriple_Interpolation; FCurve extrapolation), and the curve flags of the C interface.
INTERPOLATION = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}
EXTRAPOLATION = {"CONSTANT": 0, "LINEAR": 1}
DISCRETE = 1
INTEGER = 2

_OK = 0


class RigError(RuntimeError):
    """A failure inside mkr-rig (its message; a Rust panic is one too)."""


_P = C.c_void_p
_SZ = C.c_size_t
_lib = None


def library_path() -> Path:
    env = os.environ.get("MK_RIG_LIB")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "mkr" / "target" / "release" / "libmkr_rig.so"


# Every function's argument types (all return an `int32` status but those in `_RESTYPE`).
_SIG = {
    "mkr_rig_open": [_P, _SZ, _P],
    "mkr_rig_open_parts": [_P, _SZ, _P, _SZ, _P, _P, _P, _SZ, _P, _P, _SZ, _P],
    "mkr_rig_sampler": [_P, _P, _SZ, C.c_bool, _P],
    "mkr_rig_scene_set_keys": [_P, _P, _P, _P, _SZ, _P, _P, _SZ, _SZ, _P, _P, _P, _P, _P, _P, _P],
    "mkr_rig_settle_info": [_P, _P],
    "mkr_rig_settle_info_since": [_P, C.c_uint64, _P],
    "mkr_rig_scene_pin": [_P, _P],
    "mkr_rig_settle": [_P, C.c_double, _P, _SZ, _P, _SZ],
    "mkr_rig_scene_patch": [_P, _P, _SZ, _P, _P, _P, _SZ, _P, _P, _SZ, C.c_uint8, _P],
    "mkr_rig_settle_part": [_P, C.c_double, _P, _SZ, _P, _SZ, _P, _SZ, _P, _SZ],
    "mkr_rig_settle_scan": [_P, _P, _SZ, _P, _SZ, _P],
    "mkr_rig_settle_variables": [_P, C.c_double, _P, _SZ, _P, _SZ, _P, _SZ],
    "mkr_rig_sample": [_P, _P, _SZ, _P, _P, _SZ],
    "mkr_rig_curves_eval": [_SZ, _P, _P, _P, _P, _P, _P, _P, _P, _P, _SZ, _P, _SZ],
    "mkr_rig_curve_eval": [_SZ, _P, _P, _P, _P, C.c_uint8, C.c_uint8, _P, _SZ, _P],
    "mkr_rig_mesh_counts": [_P, _SZ, _P, _P],
    "mkr_rig_skin": [_P, _P, _SZ, _P, _SZ, _P],
    "mkr_rig_skin_counts": [_P, _P],
    "mkr_rig_skin_topology": [_P, _P, _SZ, _P, _SZ],
    "mkr_rig_skin_eval": [_P, _P, _SZ, _P, _SZ, _P, _SZ, _P, _SZ, _P, _SZ],
    "mkr_rig_bvh": [_P, _SZ, _P, _SZ, _P, _SZ, _P],
    "mkr_rig_bvh_query": [_P, _P, _P, _P, _SZ, _P, _P, _P, _P],
    "mkr_rig_normalise_keys": [_P, _SZ, _P, _P, _P],
    "mkr_rig_recalc_handles": [_SZ, _P, _P, _P, _P, _P, _P, _P, _P, _P],
    "mkr_rig_recalc_handles_init": [_SZ, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P],
    "mkr_rig_fill_rows": [_P, _SZ, _P, _SZ],
    "mkr_rig_curve_bounds": [_P, _P, _SZ, _P, _SZ, _P, _SZ, C.c_uint8],
    "mkr_rig_curve_mesh_counts": [_P, _P, _SZ, _P, _P],
    "mkr_rig_curve_mesh": [_P, _P, _SZ, _P, _SZ, _P, _SZ, _P, _SZ, _P],
    "mkr_rig_curves_bounds": [_P, _P, _SZ, _P, _SZ, C.c_uint8, _P, _SZ, _P],
    "mkr_rig_apply_world": [_P, _P, _P, _P, _P],
    "mkr_rig_inverse_f32": [_P, _SZ, _P],
    "mkr_rig_world_frames": [_SZ, _SZ, _P, _P, _SZ, _P, _P, _SZ, _P, _P],
    "mkr_rig_sim_quats": [_SZ, _SZ, _P, _SZ, _P, _P],
    "mkr_rig_sim_far": [_SZ, _SZ, _P, _P, _SZ, _P, _P, _P, _P, _P, _SZ, _P, _P, C.c_double, C.c_double, _P],
    "mkr_rig_parent_matrix_f32": [_SZ, _P, _P, _P, _P, _P, _P],
    "mkr_rig_skin_points": [_P, _P, _SZ, _P, _SZ, _P, _SZ, _P, _P, _SZ, _P, _SZ],
    "mkr_rig_held_counts": [_P, _P],
    "mkr_rig_hold": [_P, _P, _P],
    "mkr_rig_clock": [_P, _P, C.c_uint8, _P],
    "mkr_rig_scene_oldest_version": [_P],
    "mkr_rig_scene_version": [_P],
    "mkr_rig_bvh_triangle_count": [_P],
    "mkr_rig_scene_free": [_P],
    "mkr_rig_sampler_free": [_P],
    "mkr_rig_skin_free": [_P],
    "mkr_rig_bvh_free": [_P],
    "mkr_rig_sampler_info": [_P],
    "mkr_rig_last_error": [],
}
_RESTYPE = {
    "mkr_rig_scene_oldest_version": C.c_uint64,
    "mkr_rig_scene_version": C.c_uint64,
    "mkr_rig_bvh_triangle_count": _SZ,
    "mkr_rig_scene_free": None,
    "mkr_rig_sampler_free": None,
    "mkr_rig_skin_free": None,
    "mkr_rig_bvh_free": None,
    "mkr_rig_sampler_info": C.c_char_p,
    "mkr_rig_last_error": C.c_char_p,
}


class _Lib:
    """The library's functions, each looked up at its first call (its prototype set then): a library older than
    this binding fails only the calls that need what it lacks."""

    def __init__(self, cdll: C.CDLL, path: Path):
        self._cdll = cdll
        self._path = path

    def bind(self, name: str, argtypes: list, restype=C.c_int32):
        """A function another module of the library adds (its prototype registered here), looked up at its first
        call like this binding's own: an older library fails only that call, asking for a rebuild."""
        _SIG.setdefault(name, argtypes)
        if restype is not C.c_int32:
            _RESTYPE.setdefault(name, restype)
        return getattr(self, name)

    def __getattr__(self, name: str):
        if name not in _SIG:
            raise AttributeError(name)
        try:
            f = getattr(self._cdll, name)
        except AttributeError:
            msg = f"{self._path} lacks {name}: the shared library is older than rig.py: ask the director to rebuild"

            def missing(*_args):
                raise RigError(msg)

            return missing
        f.argtypes = _SIG[name]
        f.restype = _RESTYPE.get(name, C.c_int32)
        setattr(self, name, f)
        return f


def lib() -> _Lib:
    """The loaded library (once); `RigError` when it is missing or of another interface version."""
    global _lib
    if _lib is not None:
        return _lib
    path = library_path()
    if not path.is_file():
        raise RigError(f"mkr-rig library not found: {path} (build it: cargo build --release -p mkr-rig --features cabi)")
    L = C.CDLL(str(path))
    L.mkr_rig_abi_version.restype = C.c_uint32
    if L.mkr_rig_abi_version() != ABI_VERSION:
        raise RigError(f"{path}: interface version {L.mkr_rig_abi_version()}, this binding speaks {ABI_VERSION}")
    _lib = _Lib(L, path)
    return _lib


def _check(status: int) -> None:
    if status != _OK:
        raise RigError(lib().mkr_rig_last_error().decode("utf-8", "replace"))


def _ptr(a: np.ndarray | None) -> int | None:
    return None if a is None else a.ctypes.data


def _arr(a, dtype, what: str, ndim: int | None = None) -> np.ndarray:
    """`a` as a C-contiguous array of `dtype` (no copy when it already is one)."""
    out = np.ascontiguousarray(a, dtype=dtype)
    if ndim is not None and out.ndim != ndim:
        raise RigError(f"{what}: {out.ndim} dimensions, not {ndim}")
    return out


def _text(s: str | bytes) -> bytes:
    return s if isinstance(s, bytes) else str(s).encode("utf-8")


class Scene:
    """A scene in the library; frees itself. `keep`: the arrays it borrows."""

    def __init__(self, handle: int, keep: tuple = (), version: int = 0, infos: dict | None = None):
        self._h = handle
        # The arrays each live version of the scene borrows, by version.
        self._keep = {version: keep}
        # `settle_info` by version, shared with this scene's pins.
        self._infos = {} if infos is None else infos

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h and _lib is not None:
            _lib.mkr_rig_scene_free(h)

    def sampler(self, objects=(), armatures=None, shape_keys=(), hide_render=(), slots=(), strict=False) -> "Sampler":
        """An evaluator for a request, built once, sampling any frames:
        - `objects`: names whose `matrix_world` is wanted;
        - `armatures`: `{armature object: None (every bone) | [bone names]}` (or a list of names: every bone): each
          bone's `pose_bone.matrix` (armature space);
        - `shape_keys`: shape key datablocks (`bpy.data.shape_keys` names): their blocks' values;
        - `hide_render`: object names;
        - `slots`: animated or driven properties, `(collection, name, path, index)` or with a fifth, `embedded`
          (`"node_tree"`), e.g. `("objects", "Cube", '["mk_x"]', 0)`.
        Only matrices asked: the evaluator is scoped to them (and what they depend on). `strict`: the evaluator's first
        unsupported thing is an error (else `Sampler.unsupported` lists them)."""
        if armatures is None:
            armatures = {}
        elif not isinstance(armatures, dict):
            armatures = {a: None for a in armatures}
        req = {
            "objects": list(objects),
            "armatures": [{"name": a, "bones": None if b is None else list(b)} for a, b in armatures.items()],
            "shape_keys": list(shape_keys),
            "hide_render": list(hide_render),
            "slots": [
                {"collection": s[0], "name": s[1], "path": s[2], "index": int(s[3]),
                 "embedded": s[4] if len(s) > 4 else None}
                for s in slots
            ],
        }
        body = json.dumps(req).encode()
        out = C.c_void_p()
        _check(lib().mkr_rig_sampler(self._h, body, len(body), bool(strict), C.byref(out)))
        return Sampler(out.value, self)

    def sample(self, frames, **request) -> dict:
        """`self.sampler(**request).sample(frames)`."""
        return self.sampler(**request).sample(frames)

    def set_keys(self, keys: dict, curves, key_start, key_count, ext_start=None, discrete=False, integer=False,
                 extrapolation="CONSTANT") -> int:
        """A new version of the scene: its key arrays are now `keys` (as `open_parts` takes them; borrowed, kept
        alive here while a version uses them), and F-curves `curves` (indices into the scene file's `fcurves`) have
        keys `key_start[c]:key_start[c] + key_count[c]`, handle rows from `ext_start[c]` (-1 or None: none),
        `discrete`, `integer` and `extrapolation` (one, or one per curve). Every other curve keeps its ranges. The
        structure is copied, not parsed again; samplers and skins move to the new version on their next call (their
        evaluator built again). Returns the version."""
        k = _key_arrays(keys)
        ci = _arr(curves, np.uint32, "curves", 1)
        n = len(ci)
        ks = np.ascontiguousarray(np.broadcast_to(np.asarray(key_start, dtype=np.uint64), (n,)))
        kc = np.ascontiguousarray(np.broadcast_to(np.asarray(key_count, dtype=np.uint64), (n,)))
        es = np.full(n, -1, np.int64) if ext_start is None else np.ascontiguousarray(
            np.broadcast_to(np.asarray([-1 if e is None else e for e in np.atleast_1d(ext_start)], dtype=np.int64), (n,)))
        fl = _flags(discrete, integer, n)
        ex = _per_curve(extrapolation, EXTRAPOLATION, n, "extrapolation")
        v = C.c_uint64()
        _check(lib().mkr_rig_scene_set_keys(
            self._h, _ptr(k["key_frame"]), _ptr(k["key_value"]), _ptr(k["key_interp"]), len(k["key_frame"]),
            _ptr(k["key_ext_f32"]), _ptr(k["key_ext_u8"]), len(k["key_ext_f32"]), n, ci.ctypes.data, ks.ctypes.data,
            kc.ctypes.data, es.ctypes.data, fl.ctypes.data, ex.ctypes.data, C.byref(v)))
        self._keep[v.value] = tuple(k.values())
        self._prune()
        return v.value

    def patch(self, text: bytes | str, keys: dict | None = None) -> int:
        """A new version of the scene from a structural patch (`scene::Scene::patch`: records replaced, added or
        removed by kind, animation data by owner, F-curves by index, the scene's settings and view layers; the
        records it does not name shared, not parsed again). `keys`: the new version's key arrays (as `set_keys`
        takes them; borrowed, kept alive here), None for this version's. Samplers and skins move to the new version
        on their next call. Returns the version; `RigError` ("patch: ...") names what it cannot do."""
        t = _text(text)
        v = C.c_uint64()
        if keys is None:
            _check(lib().mkr_rig_scene_patch(self._h, t, len(t), None, None, None, 0, None, None, 0, 0, C.byref(v)))
            self._keep[v.value] = self._keep[max(self._keep)]
        else:
            k = _key_arrays(keys)
            _check(lib().mkr_rig_scene_patch(
                self._h, t, len(t), _ptr(k["key_frame"]), _ptr(k["key_value"]), _ptr(k["key_interp"]),
                len(k["key_frame"]), _ptr(k["key_ext_f32"]), _ptr(k["key_ext_u8"]), len(k["key_ext_f32"]), 1,
                C.byref(v)))
            self._keep[v.value] = tuple(k.values())
        self._prune()
        return v.value

    def _prune(self) -> None:
        """Lets go of the arrays of versions nothing holds any more."""
        if len(self._keep) > 1:
            oldest = lib().mkr_rig_scene_oldest_version(self._h)
            for old in [x for x in self._keep if x < oldest]:
                del self._keep[old]

    @property
    def version(self) -> int:
        """The current version's number (0 when opened; each `set_keys` counts on)."""
        return lib().mkr_rig_scene_version(self._h)

    def pin(self) -> "Scene":
        """The current version, held: a scene of its own (every verb: `sampler`, `skin`, `settle`, `curve_bounds`)
        that keeps this version's structure and key arrays while this scene moves on with `set_keys`. Its evaluator
        is built on its first use only. Dropping it lets the version go."""
        out = C.c_void_p()
        _check(lib().mkr_rig_scene_pin(self._h, C.byref(out)))
        v = self.version
        return Scene(out.value, keep=self._keep[v], version=v, infos=self._infos)

    def settle_info(self) -> dict:
        """What `settle` writes, in its order: `{"version", "slots": [[collection, name, embedded, path, index]...],
        "objects": [names]}` (every animated or driven property; every object)."""
        v = self.version
        info = self._infos.get(v)
        if info is None:
            # A change from the latest earlier version known here: only what it adds crosses (whole lists otherwise).
            base = max((k for k in self._infos if k < v), default=None)
            p = C.c_char_p()
            _check(lib().mkr_rig_settle_info_since(self._h, 2**64 - 1 if base is None else base, C.byref(p)))
            d = json.loads(p.value.decode())
            old = self._infos.get(d["base"]) if d["base"] is not None else None
            info = {"version": d["version"]}
            for k in ("slots", "objects", "variables"):
                info[k] = d[k] if old is None else old[k][:d[k + "_from"]] + d[k]
            self._infos[v] = info
        return info

    def settle(self, frame: float, variables: bool = False) -> tuple:
        """Every slot `[S]` and every object's `matrix_world` `[N, 4, 4]` on `frame` (`settle_info`'s order); with
        `variables`, also every driver variable's value `[V]` (`settle_info()["variables"]`: what Blender writes into
        `driver.variables[i].targets[0].value` on a frame change; NaN where the evaluator does not run the driver)."""
        info = self.settle_info()
        slots = np.empty(len(info["slots"]))
        mats = np.empty((len(info["objects"]), 4, 4))
        if not variables:
            _check(lib().mkr_rig_settle(self._h, float(frame), slots.ctypes.data, slots.size, mats.ctypes.data,
                                        mats.size))
            return slots, mats
        if "variables" not in info:
            raise RigError(f"{library_path()} gives no driver variables: a library older than this binding (rebuild it)")
        vs = np.empty(len(info["variables"]))
        _check(lib().mkr_rig_settle_variables(self._h, float(frame), slots.ctypes.data, slots.size, mats.ctypes.data,
                                              mats.size, vs.ctypes.data, vs.size))
        return slots, mats, vs

    def settle_part(self, frame: float, objects, want, slots_out: np.ndarray, matrices_out: np.ndarray) -> None:
        """`settle` of part of the frame, into the caller's full-size arrays (`slots_out` `[S]`, `matrices_out`
        `[N, 4, 4]` float64, C-contiguous): the `matrix_world` of `objects` and the slots `want` (indices into
        `settle_info()`'s lists), bit for bit what `settle` gives there; every other entry left as it is. Runs only
        what they depend on (the cut kept with the version)."""
        o = _arr(objects, np.uint32, "objects", 1)
        w = _arr(want, np.uint32, "want", 1)
        for a, dt, what in ((slots_out, np.float64, "slots_out"), (matrices_out, np.float64, "matrices_out")):
            if not (isinstance(a, np.ndarray) and a.dtype == dt and a.flags.c_contiguous):
                raise RigError(f"settle_part: {what} must be a C-contiguous float64 array")
        _check(lib().mkr_rig_settle_part(self._h, float(frame), o.ctypes.data, len(o), w.ctypes.data, len(w),
                                         slots_out.ctypes.data, slots_out.size, matrices_out.ctypes.data,
                                         matrices_out.size))

    def settle_scan(self, frames, want) -> np.ndarray:
        """For each slot of `want` (indices into `settle_info()`'s slots), the index of the last of `frames` on which
        its value is 0 (`settle_part`'s value there), -1 for none: `[len(want)]` int64. The frames from the end in
        blocks on all cores, until each slot has one."""
        fr = _arr(frames, np.float64, "frames", 1)
        w = np.ascontiguousarray(want, dtype=np.uint32).reshape(-1)
        out = np.empty(len(w), np.int64)
        _check(lib().mkr_rig_settle_scan(self._h, fr.ctypes.data, len(fr), w.ctypes.data, len(w), out.ctypes.data))
        return out

    def skin(self, obj: str, mesh_dir) -> "Skin":
        """Mesh object `obj` evaluated (its relative shape keys and Armature modifiers, from the scene's whole
        evaluator; `mesh_dir`: its mesh dump), built once: `Skin.positions(frames)` and the rest."""
        o, d = _text(obj), _text(os.fspath(mesh_dir))
        out = C.c_void_p()
        _check(lib().mkr_rig_skin(self._h, o, len(o), d, len(d), C.byref(out)))
        return Skin(out.value, self)


    def skin_points(self, arm: str, points, bone_names, weights, frames) -> np.ndarray:
        """Loose points skinned by armature object `arm` on `frames`, as Blender evaluates a helper mesh of them
        parented to `arm` (identity parent inverse) with one Armature modifier on `arm` and a vertex group per bone
        of `bone_names` (`weights` `[n, B]`: a point is in a group where its weight is above 0): `[F, n, 3]` float32,
        the armature's space (`points` `[n, 3]` in its rest space)."""
        p = _arr(points, np.float32, "points", 2)
        names = [str(b) for b in bone_names]
        w = _arr(weights, np.float32, "weights", 2)
        if p.shape[1:] != (3,) or w.shape != (len(p), len(names)):
            raise RigError(f"skin_points: points {p.shape}, weights {w.shape}, {len(names)} bones")
        fr = _arr(frames, np.float64, "frames", 1)
        out = np.empty((len(fr), len(p), 3), dtype=np.float32)
        a, b = _text(arm), json.dumps(names).encode()
        _check(lib().mkr_rig_skin_points(self._h, a, len(a), p.ctypes.data, len(p), b, len(b), w.ctypes.data,
                                         fr.ctypes.data, len(fr), out.ctypes.data, out.size))
        return out

    def curve_bounds(self, obj: str, frames, of: str = "mesh") -> np.ndarray:
        """Curve object `obj`'s bounds on `frames`: `[F, 8, 3]` float32, object space, Blender's corner order.
        `of="mesh"`: the scene object's `bound_box` (and so `dimensions`): the bounds of the mesh its bevel makes;
        `of="points"`: the evaluated object's `bound_box` (`evaluated_get(depsgraph)`) and an auto texture space's
        extent: its control points each widened by its radius."""
        kinds = {"mesh": 0, "points": 1}
        if of not in kinds:
            raise RigError(f"curve_bounds: of={of!r}, not 'mesh' or 'points'")
        fr = _arr(frames, np.float64, "frames", 1)
        out = np.empty((len(fr), 8, 3), dtype=np.float32)
        o = _text(obj)
        _check(lib().mkr_rig_curve_bounds(self._h, o, len(o), fr.ctypes.data, len(fr), out.ctypes.data, out.size,
                                          kinds[of]))
        return out


    def curve_mesh(self, obj: str, frames) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Curve object `obj`'s bevelled mesh on `frames` (the mesh `curve_bounds(of="mesh")` bounds), object space:
        `(positions [F, Vmax, 3] f32, triangles [F, Tmax, 3] u32 (caps first, the mesh's winding), counts [F, 2] i64
        (vertices, triangles that frame))`; rows past a frame's counts are zero."""
        o = _text(obj)
        nv, nt = C.c_size_t(), C.c_size_t()
        _check(lib().mkr_rig_curve_mesh_counts(self._h, o, len(o), C.byref(nv), C.byref(nt)))
        fr = _arr(frames, np.float64, "frames", 1)
        pos = np.zeros((len(fr), nv.value, 3), dtype=np.float32)
        tri = np.zeros((len(fr), nt.value, 3), dtype=np.uint32)
        cnt = np.zeros((len(fr), 2), dtype=np.int64)
        _check(lib().mkr_rig_curve_mesh(self._h, o, len(o), fr.ctypes.data, len(fr), pos.ctypes.data, pos.size,
                                        tri.ctypes.data, tri.size, cnt.ctypes.data))
        return pos, tri, cnt

    def curves_bounds(self, objs, frames, of: str = "mesh") -> tuple[np.ndarray, dict]:
        """`curve_bounds` of many curve objects in one evaluation of each frame: `([C, 8, 3]` for one frame, else
        `[F, C, 8, 3]`, a refused curve's rows NaN; `{name: why}` of the refused)."""
        kinds = {"mesh": 0, "points": 1}
        if of not in kinds:
            raise RigError(f"curves_bounds: of={of!r}, not 'mesh' or 'points'")
        objs = list(objs)
        one = np.ndim(frames) == 0
        fr = _arr(np.atleast_1d(frames), np.float64, "frames", 1)
        out = np.empty((len(fr), len(objs), 8, 3), dtype=np.float32)
        names = json.dumps(objs).encode()
        p = C.c_char_p()
        _check(lib().mkr_rig_curves_bounds(self._h, names, len(names), fr.ctypes.data, len(fr), kinds[of],
                                           out.ctypes.data, out.size, C.byref(p)))
        refused = {objs[k]: why for k, why in json.loads(p.value.decode())}
        return (out[0] if one else out), refused


class Sampler:
    """A request on a scene; `sample(frames)` evaluates them on all cores."""

    def __init__(self, handle: int, scene: Scene):
        self._h = handle
        self.scene = scene  # keeps the scene (and the arrays it borrows) alive
        info = json.loads(lib().mkr_rig_sampler_info(handle).decode())
        self.outputs: list[dict] = info["outputs"]
        self.unsupported: list[str] = info["unsupported"]
        self.scoped: bool = info["scoped"]

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h and _lib is not None:
            _lib.mkr_rig_sampler_free(h)

    def sample(self, frames) -> dict:
        """The request's values on `frames` (Blender's frame numbers, any order): `{"objects": [F, N, 4, 4],
        "bones": {armature: [F, B, 4, 4]}, "shape_keys": {datablock: [F, K]}, "hide_render": [F, N] bool,
        "slots": [F, S]}` (only what was asked), float64; the names of each axis are in `self.outputs`."""
        fr = _arr(frames, np.float64, "frames", 1)
        n = len(fr)
        arrays = []
        for o in self.outputs:
            dtype = np.uint8 if o["dtype"] == "uint8" else np.float64
            arrays.append(np.empty((n, *o["shape"]), dtype=dtype))
        ptrs = (C.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])
        lens = (C.c_size_t * len(arrays))(*[a.size for a in arrays])
        _check(lib().mkr_rig_sample(self._h, fr.ctypes.data, n, ptrs, lens, len(arrays)))
        self.scene._prune()
        out: dict = {}
        for o, a in zip(self.outputs, arrays):
            k = o["kind"]
            if k in ("bones", "shape_keys"):
                out.setdefault(k, {})[o["name"]] = a
            elif k == "hide_render":
                out[k] = a.view(np.bool_)
            else:
                out[k] = a
        return out


class _SkinCounts(C.Structure):
    _fields_ = [("vertices", C.c_size_t), ("corners", C.c_size_t), ("faces", C.c_size_t), ("triangles", C.c_size_t)]


class Skin:
    """A scene's mesh object evaluated on any frames, in parallel (`Scene.skin`)."""

    def __init__(self, handle: int, scene: Scene):
        self._h = handle
        self.scene = scene
        c = _SkinCounts()
        _check(lib().mkr_rig_skin_counts(handle, C.byref(c)))
        self.vertex_count, self.corner_count, self.face_count, self.triangle_count = (
            c.vertices, c.corners, c.faces, c.triangles)
        self.face_offsets = np.empty(self.face_count + 1, dtype=np.uint32)
        self.corner_verts = np.empty(self.corner_count, dtype=np.uint32)
        _check(lib().mkr_rig_skin_topology(handle, self.face_offsets.ctypes.data, self.face_offsets.size,
                                           self.corner_verts.ctypes.data, self.corner_verts.size))

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h and _lib is not None:
            _lib.mkr_rig_skin_free(h)

    def evaluate(self, frames, positions=True, world=False, bound_box=False, corner_normals=False) -> dict:
        """What is asked on every frame, in one pass: `positions` `[F, V, 3]` float32 (object space, as Blender's
        evaluated mesh holds them), `world` `[F, V, 3]` float64 (`matrix_world @ positions`), `bound_box`
        `[F, 8, 3]` float32 (object space, Blender's corner order), `corner_normals` `[F, corners, 3]` float32."""
        fr = _arr(frames, np.float64, "frames", 1)
        n, nv = len(fr), self.vertex_count
        want = {
            "positions": (positions, (n, nv, 3), np.float32),
            "world": (world, (n, nv, 3), np.float64),
            "bound_box": (bound_box, (n, 8, 3), np.float32),
            "corner_normals": (corner_normals, (n, self.corner_count, 3), np.float32),
        }
        out = {k: np.empty(shape, dtype=dt) for k, (on, shape, dt) in want.items() if on}
        args = []
        for k in want:
            a = out.get(k)
            args += [None, 0] if a is None else [a.ctypes.data, a.size]
        _check(lib().mkr_rig_skin_eval(self._h, fr.ctypes.data, n, *args))
        self.scene._prune()
        return out

    def positions(self, frames) -> np.ndarray:
        return self.evaluate(frames)["positions"]

    def world(self, frames) -> np.ndarray:
        return self.evaluate(frames, positions=False, world=True)["world"]

    def bound_box(self, frames) -> np.ndarray:
        return self.evaluate(frames, positions=False, bound_box=True)["bound_box"]

    def corner_normals(self, frames) -> np.ndarray:
        return self.evaluate(frames, positions=False, corner_normals=True)["corner_normals"]

    def bvh(self, frame: float, world: bool = False) -> "Bvh":
        """A BVH over the mesh's polygons on `frame` (object space, or world space), as
        `BVHTree.FromPolygons(vertices, polygons)` of the evaluated mesh."""
        v = self.evaluate([frame], positions=not world, world=world)["world" if world else "positions"][0]
        return Bvh(v, self.face_offsets, self.corner_verts)


class Bvh:
    """A BVH over polygons (`face_offsets` `[P + 1]` into `corner_verts`) or, with `face_offsets` None, triangles
    (`corner_verts` `[T, 3]`): `mathutils.bvhtree.BVHTree.FromPolygons` answers, batched."""

    def __init__(self, vertices, face_offsets, corner_verts):
        v = _arr(vertices, np.float64, "vertices", 2)
        if v.shape[1:] != (3,):
            raise RigError(f"bvh: vertices {v.shape}, not [V, 3]")
        fo = None if face_offsets is None else _arr(face_offsets, np.uint32, "face_offsets", 1)
        cv = _arr(corner_verts, np.uint32, "corner_verts").ravel()
        out = C.c_void_p()
        _check(lib().mkr_rig_bvh(v.ctypes.data, len(v), _ptr(fo), 0 if fo is None else len(fo), cv.ctypes.data,
                                 len(cv), C.byref(out)))
        self._h = out.value
        self.triangle_count = lib().mkr_rig_bvh_triangle_count(self._h)

    @classmethod
    def from_polygons(cls, vertices, polygons) -> "Bvh":
        """From a list of polygons (vertex index lists), as `BVHTree.FromPolygons(vertices, polygons)`."""
        sizes = np.fromiter((len(p) for p in polygons), dtype=np.uint32, count=len(polygons))
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
        corners = np.fromiter((i for p in polygons for i in p), dtype=np.uint32, count=int(offsets[-1]))
        return cls(vertices, offsets, corners)

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h and _lib is not None:
            _lib.mkr_rig_bvh_free(h)

    def _query(self, points, rays, distance) -> dict:
        p = _arr(points, np.float64, "points").reshape(-1, 3)
        n = len(p)
        r = None if rays is None else _arr(rays, np.float64, "directions").reshape(-1, 3)
        if r is not None and len(r) != n:
            raise RigError(f"bvh: {n} origins, {len(r)} directions")
        d = np.ascontiguousarray(np.broadcast_to(np.asarray(distance, dtype=np.float64), (n,)))
        out = {"location": np.empty((n, 3)), "normal": np.empty((n, 3)), "index": np.empty(n, dtype=np.int64),
               "distance": np.empty(n)}
        _check(lib().mkr_rig_bvh_query(self._h, p.ctypes.data, _ptr(r), d.ctypes.data, n,
                                       *(out[k].ctypes.data for k in ("location", "normal", "index", "distance"))))
        return out

    def find_nearest_many(self, points, distance=np.inf) -> dict:
        """Per point (`[Q, 3]`): the nearest point of the polygons within `distance` (one, or one per point):
        `{location [Q, 3], normal [Q, 3], index [Q] (-1: none within; the others NaN), distance [Q]}`."""
        return self._query(points, None, distance)

    def ray_cast_many(self, origins, directions, distance=np.inf) -> dict:
        """Per ray: its first crossing within `distance` (along the normalised direction), as `find_nearest_many`."""
        return self._query(origins, directions, distance)

    @staticmethod
    def _one(r: dict):
        i = int(r["index"][0])
        if i < 0:
            return None, None, None, None
        return r["location"][0], r["normal"][0], i, float(r["distance"][0])

    def find_nearest(self, point, distance=np.inf):
        """`(location, normal, index, distance)`, or four Nones: `BVHTree.find_nearest`'s answer."""
        return self._one(self._query([point], None, distance))

    def ray_cast(self, origin, direction, distance=np.inf):
        """`(location, normal, index, distance)`, or four Nones: `BVHTree.ray_cast`'s answer."""
        return self._one(self._query([origin], [direction], distance))


def open(directory) -> Scene:  # noqa: A001 (the module's verb)
    """The scene file in `directory` (`scene.json` and its arrays)."""
    d = _text(os.fspath(directory))
    out = C.c_void_p()
    _check(lib().mkr_rig_open(d, len(d), C.byref(out)))
    return Scene(out.value)


def mesh_counts(mesh_dir) -> tuple[int, int]:
    """A mesh dump's vertex and triangle counts."""
    d = _text(os.fspath(mesh_dir))
    v, t = C.c_size_t(), C.c_size_t()
    _check(lib().mkr_rig_mesh_counts(d, len(d), C.byref(v), C.byref(t)))
    return v.value, t.value


def _key_arrays(keys: dict) -> dict:
    """The five key arrays as the library borrows them (no copy when they already are so)."""
    k = {
        "key_frame": _arr(keys["key_frame"], np.float32, "key_frame", 1),
        "key_value": _arr(keys["key_value"], np.float32, "key_value", 1),
        "key_interp": _arr(keys["key_interp"], np.uint8, "key_interp", 1),
        "key_ext_f32": _arr(keys["key_ext_f32"], np.float32, "key_ext_f32").reshape(-1, 7),
        "key_ext_u8": _arr(keys["key_ext_u8"], np.uint8, "key_ext_u8").reshape(-1, 3),
    }
    for a, b in (("key_value", "key_frame"), ("key_interp", "key_frame"), ("key_ext_u8", "key_ext_f32")):
        if len(k[a]) != len(k[b]):
            raise RigError(f"keys: {a} has {len(k[a])} rows, {b} {len(k[b])}")
    return k


def open_parts(scene_json: bytes | str, keys: dict, directory="") -> Scene:
    """A scene from `scene.json`'s text and its key arrays in memory: `keys` maps `key_frame`, `key_value` (`[N]`
    float32), `key_interp` (`[N]` uint8), `key_ext_f32` (`[M, 7]` float32), `key_ext_u8` (`[M, 3]` uint8). The scene
    borrows them (no copy when they are already C-contiguous of those types; they must not change while it lives)."""
    text = _text(scene_json)
    k = _key_arrays(keys)
    d = _text(os.fspath(directory))
    out = C.c_void_p()
    _check(lib().mkr_rig_open_parts(
        text, len(text), d, len(d),
        _ptr(k["key_frame"]), _ptr(k["key_value"]), _ptr(k["key_interp"]), len(k["key_frame"]),
        _ptr(k["key_ext_f32"]), _ptr(k["key_ext_u8"]), len(k["key_ext_f32"]),
        C.byref(out),
    ))
    return Scene(out.value, keep=tuple(k.values()))


def _codes(a, table: dict, what: str) -> np.ndarray:
    if isinstance(a, str):
        return np.array([table[a]], dtype=np.uint8)
    a = np.asarray(a)
    if a.dtype.kind in "US":
        return np.array([table[str(x)] for x in a.ravel()], dtype=np.uint8).reshape(a.shape)
    return _arr(a, np.uint8, what)


def _flags(discrete, integer, n: int) -> np.ndarray:
    d = np.broadcast_to(np.asarray(discrete, dtype=bool), (n,))
    i = np.broadcast_to(np.asarray(integer, dtype=bool), (n,))
    return (d * DISCRETE + i * INTEGER).astype(np.uint8)


def curve_eval(frames, values, interpolation, at, handles=None, extrapolation="CONSTANT", discrete=False,
               integer=False) -> np.ndarray:
    """One F-curve's values at the frames `at`, as Blender's `FCurve.evaluate` gives them. Keys: `frames`, `values`
    (sorted by frame), `interpolation` (Blender's codes or names: constant, linear, Bezier; an easing is an error),
    `handles` (`[N, 4]`: left x, y, right x, y, as stored; needed when a key is Bezier). `extrapolation`: `CONSTANT` or
    `LINEAR` (or 0, 1); `discrete`, `integer`: the curve's DISCRETE_VALUES and INT_VALUES flags."""
    fr = _arr(frames, np.float64, "frames", 1)
    n = len(fr)
    va = _arr(values, np.float64, "values", 1)
    ip = np.broadcast_to(_codes(interpolation, INTERPOLATION, "interpolation"), (n,)).copy()
    if len(va) != n:
        raise RigError(f"curve: {n} frames, {len(va)} values")
    h = None if handles is None else _arr(handles, np.float64, "handles", 2)
    if h is not None and h.shape != (n, 4):
        raise RigError(f"curve: handles {h.shape}, not ({n}, 4)")
    t = _arr(at, np.float64, "at", 1)
    out = np.empty(len(t))
    ex = int(_codes(extrapolation, EXTRAPOLATION, "extrapolation").ravel()[0])
    fl = int(_flags(discrete, integer, 1)[0])
    _check(lib().mkr_rig_curve_eval(n, fr.ctypes.data, va.ctypes.data, ip.ctypes.data, _ptr(h), ex, fl,
                                    t.ctypes.data, len(t), out.ctypes.data))
    return out


def curves_eval(key_start, frames, values, interpolation, at, sample_start=None, handles=None,
                extrapolation="CONSTANT", discrete=False, integer=False) -> np.ndarray:
    """Many F-curves at once, in parallel. Curve `c`'s keys are rows `key_start[c]:key_start[c + 1]` of `frames`,
    `values`, `interpolation`, `handles` (as `curve_eval`'s; `key_start` `[C + 1]` from 0). `extrapolation`,
    `discrete`, `integer`: one for all, or one per curve. With `sample_start` (`[C + 1]`) curve `c` is evaluated at
    `at[sample_start[c]:sample_start[c + 1]]` and the result is flat like `at`; without, every curve at all of `at`:
    `[C, len(at)]`."""
    ks = _arr(key_start, np.uint64, "key_start", 1)
    nc = len(ks) - 1
    if nc < 0:
        raise RigError("curves: key_start needs C + 1 offsets")
    fr = _arr(frames, np.float64, "frames", 1)
    va = _arr(values, np.float64, "values", 1)
    ip = _codes(interpolation, INTERPOLATION, "interpolation")
    ip = np.ascontiguousarray(np.broadcast_to(ip, fr.shape) if ip.size == 1 else ip)
    if not (len(va) == len(ip) == len(fr)):
        raise RigError(f"curves: {len(fr)} frames, {len(va)} values, {len(ip)} interpolations")
    h = None if handles is None else _arr(handles, np.float64, "handles", 2)
    if h is not None and h.shape != (len(fr), 4):
        raise RigError(f"curves: handles {h.shape}, not ({len(fr)}, 4)")
    ex = np.ascontiguousarray(np.broadcast_to(_codes(extrapolation, EXTRAPOLATION, "extrapolation"), (nc,)))
    fl = _flags(discrete, integer, nc)
    t = _arr(at, np.float64, "at", 1)
    ss = None if sample_start is None else _arr(sample_start, np.uint64, "sample_start", 1)
    if ss is not None and len(ss) != nc + 1:
        raise RigError(f"curves: {nc} curves, sample_start of {len(ss)}")
    out = np.empty(len(t) if ss is not None else (nc, len(t)))
    _check(lib().mkr_rig_curves_eval(nc, ks.ctypes.data, fr.ctypes.data, va.ctypes.data, ip.ctypes.data, _ptr(h),
                                     ex.ctypes.data, fl.ctypes.data, _ptr(ss), t.ctypes.data, len(t),
                                     out.ctypes.data, out.size))
    return out


# Handles: `FCurve.update()`.
HANDLE_TYPE = {"FREE": 0, "AUTO": 1, "VECTOR": 2, "ALIGNED": 3, "AUTO_CLAMPED": 4}
SMOOTHING = {"NONE": 0, "CONT_ACCEL": 1}


def normalise_keys(frames) -> tuple[np.ndarray, np.ndarray]:
    """The keys `FCurve.update()` leaves from keys at `frames` (as written): `(source, frame)`, the index of the key
    whose value, types, interpolation and stored handles each kept key takes (its stored handles moved by
    `frame - frames[source]`), and its frame; sorted, keys nearer than 0.01 merged."""
    fr = _arr(frames, np.float64, "frames", 1)
    src = np.empty(len(fr), dtype=np.uint64)
    out = np.empty(len(fr))
    k = C.c_size_t()
    _check(lib().mkr_rig_normalise_keys(fr.ctypes.data, len(fr), src.ctypes.data, out.ctypes.data, C.byref(k)))
    return src[:k.value].astype(np.intp), out[:k.value]


def _per_curve(a, table: dict, n: int, what: str) -> np.ndarray:
    return np.ascontiguousarray(np.broadcast_to(_codes(a, table, what), (n,)))


def recalc_handles_many(key_start, frames, values, left_types, right_types, handles, smoothing="CONT_ACCEL",
                        extrapolation="CONSTANT", cyclic=False, init=None) -> np.ndarray:
    """Many curves' handles as `FCurve.update()` leaves them, in parallel, written into `handles` (`[N, 4]` float64:
    left frame, value, right frame, value; read for FREE and ALIGNED handles; returned). Curve `c`'s keys are rows
    `key_start[c]:key_start[c + 1]` (as `normalise_keys` leaves them; Blender's 32-bit numbers); `left_types`,
    `right_types`: names or RNA's codes; `smoothing` (`NONE`, `CONT_ACCEL`), `extrapolation`, `cyclic` (the curve's
    first modifier a Cycles modifier repeating both ways without limits, `handles::Ends::new`): one, or one per
    curve. `init` (4 numbers: left frame, value, right frame, value): every key's stored handles before (keys just
    made), set on all cores as they are computed, so `handles` may come uninitialised (`np.empty`). An unimplemented
    case is a `RigError` naming it and the curve."""
    ks = _arr(key_start, np.uint64, "key_start", 1)
    nc = len(ks) - 1
    fr = _arr(frames, np.float64, "frames", 1)
    n = len(fr)
    va = _arr(values, np.float64, "values", 1)
    lt = np.ascontiguousarray(np.broadcast_to(_codes(left_types, HANDLE_TYPE, "left_types"), (n,)))
    rt = np.ascontiguousarray(np.broadcast_to(_codes(right_types, HANDLE_TYPE, "right_types"), (n,)))
    if not (isinstance(handles, np.ndarray) and handles.dtype == np.float64 and handles.flags.c_contiguous
            and handles.shape == (n, 4)):
        raise RigError(f"recalc_handles: handles must be a C-contiguous float64 [{n}, 4] array")
    if len(va) != n:
        raise RigError(f"recalc_handles: {n} frames, {len(va)} values")
    sm = _per_curve(smoothing, SMOOTHING, nc, "smoothing")
    ex = _per_curve(extrapolation, EXTRAPOLATION, nc, "extrapolation")
    cy = np.ascontiguousarray(np.broadcast_to(np.asarray(cyclic, dtype=bool), (nc,)).astype(np.uint8))
    args = (nc, ks.ctypes.data, fr.ctypes.data, va.ctypes.data, lt.ctypes.data, rt.ctypes.data, sm.ctypes.data,
            ex.ctypes.data, cy.ctypes.data)
    if init is None:
        _check(lib().mkr_rig_recalc_handles(*args, handles.ctypes.data))
    else:
        t = np.ascontiguousarray(init, dtype=np.float64).reshape(4)
        _check(lib().mkr_rig_recalc_handles_init(*args, t.ctypes.data, handles.ctypes.data))
    return handles


def fill_rows(a, row) -> np.ndarray:
    """Every row of the C-contiguous array `a` (along its first axis) set to `row` (cast to `a`'s type) on all cores;
    returns `a`."""
    if not (isinstance(a, np.ndarray) and a.flags.c_contiguous and a.flags.writeable):
        raise RigError("fill_rows: a must be a writeable C-contiguous array")
    r = np.ascontiguousarray(np.broadcast_to(np.asarray(row, dtype=a.dtype), a.shape[1:]))
    if a.size:
        _check(lib().mkr_rig_fill_rows(a.ctypes.data, a.shape[0], r.ctypes.data, r.nbytes))
    return a


def recalc_handles(frames, values, left_types, right_types, smoothing="CONT_ACCEL", extrapolation="CONSTANT",
                   cyclic=False, handles=None) -> np.ndarray:
    """One curve's handles as `FCurve.update()` leaves them: `[N, 4]` (left frame, value, right frame, value);
    `handles`: the stored ones (FREE and ALIGNED keep theirs; zeros when None). See `recalc_handles_many`."""
    fr = _arr(frames, np.float64, "frames", 1)
    h = np.zeros((len(fr), 4)) if handles is None else np.array(handles, dtype=np.float64).reshape(len(fr), 4)
    return recalc_handles_many([0, len(fr)], fr, values, left_types, right_types, h, smoothing, extrapolation, cyclic)


# Holds: the stepped stage's (`held`).
class _HoldIn(C.Structure):
    _fields_ = [(n, t) for n, t in (
        ("n_curves", C.c_size_t), ("key_start", _P), ("frame", _P), ("value", _P), ("interp", _P),
        ("ext_start", _P), ("ext_f32", _P), ("ext_u8", _P), ("n_ext", C.c_size_t),
        ("extrapolation", _P), ("flags", _P), ("smoothing", _P), ("win_first", _P), ("win_count", _P),
        ("n_windows", C.c_size_t), ("step_start", _P), ("steps", _P), ("to", _P))]


class _KeysOut(C.Structure):
    _fields_ = [("n", C.c_size_t), ("frame", _P), ("value", _P), ("interp", _P), ("ext_f32", _P), ("ext_u8", _P)]


def _keys_out(n: int) -> tuple[dict, _KeysOut]:
    k = {"key_frame": np.empty(n, np.float32), "key_value": np.empty(n, np.float32),
         "key_interp": np.empty(n, np.uint8), "key_ext_f32": np.empty((n, 7), np.float32),
         "key_ext_u8": np.empty((n, 3), np.uint8)}
    return k, _KeysOut(n, *(a.ctypes.data for a in k.values()))


def windows(wins) -> dict:
    """Windows as `hold` takes them, from `[(steps, to), ...]`: `{"step_start", "steps", "to"}`."""
    steps = [np.asarray(s, dtype=np.float64) for s, _ in wins]
    return {"step_start": np.concatenate([[0], np.cumsum([len(s) for s in steps])]).astype(np.uint64),
            "steps": np.concatenate(steps) if steps else np.empty(0), "to": np.array([t for _, t in wins], np.float64)}


def hold(key_start, key_frame, key_value, key_interp, win_first, win_count, step_start, steps, to,
         ext_start=None, key_ext_f32=None, key_ext_u8=None, extrapolation="CONSTANT", discrete=False, integer=False,
         smoothing="CONT_ACCEL") -> dict:
    """The stepped stage's holds on many curves at once (`held`: `hold_all` on each, `FCurve.update()` after each
    write), in parallel. Curve `c`'s keys are rows `key_start[c]:key_start[c + 1]` of the scene file's columns
    (`key_frame`, `key_value` float32, `key_interp` uint8); its handle rows from `ext_start[c]` of `key_ext_f32`
    (`[M, 7]`) and `key_ext_u8` (`[M, 3]`), -1 or `ext_start` None for none. Its windows are
    `win_first[c]:win_first[c] + win_count[c]` (curves may share them), window `w` holding at
    `steps[step_start[w]:step_start[w + 1]]` until `to[w]` (`windows()` makes these three). `extrapolation`,
    `discrete`, `integer`, `smoothing`: one, or one per curve. Returns the held keys as the same columns (every key
    with its handle rows) and their `key_start`."""
    ks = _arr(key_start, np.uint64, "key_start", 1)
    nc = len(ks) - 1
    a = {
        "frame": _arr(key_frame, np.float32, "key_frame", 1), "value": _arr(key_value, np.float32, "key_value", 1),
        "interp": _arr(key_interp, np.uint8, "key_interp", 1),
        "ext_start": None if ext_start is None else np.ascontiguousarray(
            np.broadcast_to(np.asarray(ext_start, dtype=np.int64), (nc,))),
        "ext_f32": np.zeros((0, 7), np.float32) if key_ext_f32 is None else _arr(key_ext_f32, np.float32, "ext").reshape(-1, 7),
        "ext_u8": np.zeros((0, 3), np.uint8) if key_ext_u8 is None else _arr(key_ext_u8, np.uint8, "ext").reshape(-1, 3),
        "extrapolation": _per_curve(extrapolation, EXTRAPOLATION, nc, "extrapolation"),
        "flags": _flags(discrete, integer, nc), "smoothing": _per_curve(smoothing, SMOOTHING, nc, "smoothing"),
        "win_first": np.ascontiguousarray(np.broadcast_to(np.asarray(win_first, dtype=np.uint64), (nc,))),
        "win_count": np.ascontiguousarray(np.broadcast_to(np.asarray(win_count, dtype=np.uint64), (nc,))),
        "step_start": _arr(step_start, np.uint64, "step_start", 1), "steps": _arr(steps, np.float64, "steps", 1),
        "to": _arr(to, np.float64, "to", 1),
    }
    n = len(a["frame"])
    if not (len(a["value"]) == len(a["interp"]) == n) or len(a["ext_f32"]) != len(a["ext_u8"]):
        raise RigError("hold: key columns of different lengths")
    if len(a["step_start"]) != len(a["to"]) + 1:
        raise RigError(f"hold: {len(a['to'])} windows, step_start of {len(a['step_start'])}")
    h = _HoldIn(nc, ks.ctypes.data, a["frame"].ctypes.data, a["value"].ctypes.data, a["interp"].ctypes.data,
                _ptr(a["ext_start"]), a["ext_f32"].ctypes.data, a["ext_u8"].ctypes.data, len(a["ext_f32"]),
                a["extrapolation"].ctypes.data, a["flags"].ctypes.data, a["smoothing"].ctypes.data,
                a["win_first"].ctypes.data, a["win_count"].ctypes.data, len(a["to"]), a["step_start"].ctypes.data,
                a["steps"].ctypes.data, a["to"].ctypes.data)
    counts = np.empty(nc, dtype=np.uint64)
    _check(lib().mkr_rig_held_counts(C.byref(h), counts.ctypes.data))
    out, ko = _keys_out(int(counts.sum()))
    _check(lib().mkr_rig_hold(C.byref(h), counts.ctypes.data, C.byref(ko)))
    out["key_start"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint64)
    return out


def clock(start, end, smoothing="CONT_ACCEL") -> dict:
    """The two keys the stepped stage writes on an NLA strip's time (`_clock`): from `start` to `end`
    (`[frame, time]`), as `hold`'s columns."""
    s, e = _arr(start, np.float32, "start", 1), _arr(end, np.float32, "end", 1)
    out, ko = _keys_out(2)
    sm = int(_codes(smoothing, SMOOTHING, "smoothing").ravel()[0])
    _check(lib().mkr_rig_clock(s.ctypes.data, e.ctypes.data, sm, C.byref(ko)))
    return out


# Placing objects: what `ob.matrix_world = M` stores (`object::apply_world`, Blender's bits).
ROTATION_MODES = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"]
# The 30 channel numbers of `apply_world_many`, in order (a quaternion `(w, x, y, z)`, an axis-angle `(angle, x, y,
# z)`).
CHANNELS = [("location", 3), ("rotation_euler", 3), ("rotation_quaternion", 4), ("rotation_axis_angle", 4),
            ("scale", 3), ("delta_location", 3), ("delta_rotation_euler", 3), ("delta_rotation_quaternion", 4),
            ("delta_scale", 3)]
_PARENT_KINDS = {None: 0, "OBJECT": 1, "BONE": 2}


class _PlaceIn(C.Structure):
    _fields_ = [("n", C.c_size_t)] + [(n, _P) for n in (
        "world", "channels", "rotation_mode", "parent_kind", "parent", "parent_inverse", "bone_matrix", "bone_length",
        "bone_relative", "bone_matrix_local")]


def _mats(a, n: int, dtype, what: str) -> np.ndarray | None:
    if a is None:
        return None
    m = np.ascontiguousarray(np.broadcast_to(np.asarray(a, dtype=dtype).reshape(-1, 4, 4), (n, 4, 4)))
    return m


def apply_world_many(world, channels, rotation_mode, parent_kind=None, parent=None, parent_inverse=None,
                     bone_matrix=None, bone_length=None, bone_relative=None, bone_matrix_local=None) -> dict:
    """What `ob.matrix_world = world[i]` stores on `n` objects, Blender's bits: `world` `[n, 4, 4]` (float32 values);
    `channels` `[n, 30]` as stored (`CHANNELS`' order) with `rotation_mode` (names or `ROTATION_MODES` codes);
    `parent_kind` (None, "OBJECT", "BONE" or 0, 1, 2; one or per object): "OBJECT" (an object, armature or lattice
    parent) takes `parent` (its `matrix_world`) and `parent_inverse`; "BONE" takes `parent` (the armature object's
    `matrix_world`), `parent_inverse`, `bone_matrix` (`pose_bone.matrix`), `bone_length`, `bone_relative`
    (`use_relative_parent`), `bone_matrix_local`. Returns `{"channels" [n, 30] (location, the rotation of its mode
    and scale new; the rest as given), "matrix_basis", "matrix_local", "matrix_world" [n, 4, 4] float32}`."""
    w = np.ascontiguousarray(np.asarray(world, dtype=np.float32).reshape(-1, 4, 4))
    n = len(w)
    ch = np.ascontiguousarray(np.asarray(channels, dtype=np.float64).reshape(n, 30))
    modes = np.ascontiguousarray(np.broadcast_to(_codes(rotation_mode, {m: i for i, m in enumerate(ROTATION_MODES)},
                                                        "rotation_mode"), (n,)))
    pk = parent_kind
    if pk is None or isinstance(pk, str):
        kinds = np.full(n, _PARENT_KINDS[pk], dtype=np.uint8)
    else:
        kinds = np.ascontiguousarray(np.broadcast_to(np.asarray(
            [_PARENT_KINDS[k] if k is None or isinstance(k, str) else int(k) for k in np.atleast_1d(pk)],
            dtype=np.uint8), (n,)))
    a = {
        "parent": _mats(parent, n, np.float64, "parent"), "parent_inverse": _mats(parent_inverse, n, np.float64, "inv"),
        "bone_matrix": _mats(bone_matrix, n, np.float64, "bone"),
        "bone_matrix_local": _mats(bone_matrix_local, n, np.float64, "rest"),
        "bone_length": None if bone_length is None else np.ascontiguousarray(
            np.broadcast_to(np.asarray(bone_length, dtype=np.float64), (n,))),
        "bone_relative": None if bone_relative is None else np.ascontiguousarray(
            np.broadcast_to(np.asarray(bone_relative, dtype=bool), (n,)).astype(np.uint8)),
    }
    if kinds.any() and (a["parent"] is None or a["parent_inverse"] is None):
        raise RigError("apply_world: a parented object needs parent and parent_inverse")
    if (kinds == 2).any() and any(a[k] is None for k in ("bone_matrix", "bone_matrix_local", "bone_length",
                                                         "bone_relative")):
        raise RigError("apply_world: a bone parent needs bone_matrix, bone_length, bone_relative, bone_matrix_local")
    p = _PlaceIn(n, w.ctypes.data, ch.ctypes.data, modes.ctypes.data, kinds.ctypes.data, _ptr(a["parent"]),
                 _ptr(a["parent_inverse"]), _ptr(a["bone_matrix"]), _ptr(a["bone_length"]), _ptr(a["bone_relative"]),
                 _ptr(a["bone_matrix_local"]))
    out = {"channels": np.empty((n, 30)), "matrix_basis": np.empty((n, 4, 4), np.float32),
           "matrix_local": np.empty((n, 4, 4), np.float32), "matrix_world": np.empty((n, 4, 4), np.float32)}
    _check(lib().mkr_rig_apply_world(C.byref(p), *(out[k].ctypes.data for k in
                                                   ("channels", "matrix_basis", "matrix_local", "matrix_world"))))
    return out


def channels_array(ch: dict) -> np.ndarray:
    """An object's channels (Blender's names; missing ones at their defaults) as `apply_world_many`'s 30 numbers."""
    default = {"rotation_quaternion": (1, 0, 0, 0), "rotation_axis_angle": (0, 0, 1, 0), "scale": (1, 1, 1),
               "delta_rotation_quaternion": (1, 0, 0, 0), "delta_scale": (1, 1, 1)}
    return np.concatenate([np.asarray(ch.get(k, default.get(k, (0,) * n)), dtype=np.float64).reshape(n)
                           for k, n in CHANNELS])


def channels_dict(a) -> dict:
    """`apply_world_many`'s 30 numbers as Blender's channel names."""
    out, i = {}, 0
    for k, n in CHANNELS:
        out[k] = np.asarray(a[i:i + n])
        i += n
    return out


def apply_world(world, channels: dict, rotation_mode: str, parent=None, parent_inverse=None) -> dict:
    """What `ob.matrix_world = world` stores on one object, Blender's bits. `channels`: its channels by Blender's
    names; `parent`: None, `("OBJECT", parent_matrix_world)` or `("BONE", armature_matrix_world, pose_bone_matrix,
    bone_length, use_relative_parent, bone_matrix_local)`; `parent_inverse`: its `matrix_parent_inverse`. Returns
    `{"channels": {name: array}, "matrix_basis", "matrix_local", "matrix_world"}` (4x4 float32)."""
    kw = {}
    if parent is not None:
        kw = {"parent_kind": parent[0], "parent": parent[1], "parent_inverse": parent_inverse}
        if parent[0] == "BONE":
            kw.update(bone_matrix=parent[2], bone_length=parent[3], bone_relative=parent[4],
                      bone_matrix_local=parent[5])
    r = apply_world_many([world], [channels_array(channels)], rotation_mode, **kw)
    return {"channels": channels_dict(r["channels"][0]), "matrix_basis": r["matrix_basis"][0],
            "matrix_local": r["matrix_local"][0], "matrix_world": r["matrix_world"][0]}


def inverse_f32(m) -> np.ndarray:
    """Blender's 4x4 inverse in 32-bit floats, bit for bit (`mathutils`' `Matrix.inverted()`), of `[..., 4, 4]`."""
    a = np.ascontiguousarray(np.asarray(m, dtype=np.float32))
    shape = a.shape
    a = a.reshape(-1, 4, 4)
    out = np.empty_like(a)
    _check(lib().mkr_rig_inverse_f32(a.ctypes.data, len(a), out.ctypes.data))
    return out.reshape(shape)


def world_frames(mats, world, pick, cols, pos, rot) -> None:
    """Sampled bones' world frames as the sim stage reads its sources, on all cores: of `mats` (`[F, B, 4, 4]` pose
    matrices), the bones `pick`, each `world[f] @ mats[f, b]` (`world` `[F, 4, 4]`, the armature's world matrix, as
    `xf.matmul` multiplies; None: as they are), its translation into `pos[:, cols[i]]` (`[F, S, 3]` float64) and its
    3x3 part, each column divided by its length (at least 1e-12, `geom.unscaled`'s), into `rot[:, cols[i]]` (`[F, S,
    3, 3]` float64). `pos` and `rot` are written in place."""
    m = np.ascontiguousarray(mats, dtype=np.float32)
    F, nb = m.shape[:2]
    w = None if world is None else np.ascontiguousarray(np.asarray(world, dtype=np.float32).reshape(F, 4, 4))
    pk = np.ascontiguousarray(pick, dtype=np.uint64).reshape(-1)
    cs = np.ascontiguousarray(cols, dtype=np.uint64).reshape(-1)
    S = pos.shape[1]
    for a, shape in ((pos, (F, S, 3)), (rot, (F, S, 3, 3))):
        if not (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous and a.shape == shape):
            raise RigError(f"world_frames: out arrays must be C-contiguous float64 {shape}")
    if len(pk) != len(cs):
        raise RigError(f"world_frames: {len(pk)} picks, {len(cs)} columns")
    _check(lib().mkr_rig_world_frames(F, nb, m.ctypes.data, None if w is None else w.ctypes.data, len(pk),
                                      pk.ctypes.data, cs.ctypes.data, S, pos.ctypes.data, rot.ctypes.data))


def sim_far(pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut) -> np.ndarray:
    """The collider items out of a sim pass's reach on every frame, on all cores (`sim.far_items`' numbers): item i
    the point `points[i]` (`[n, 3]`) in the frame of column `cols[i]` of `pos` (`[F, U, 3]`) and `rot` (`[F, U, 3, 3]`),
    bounding radius `rad[i]`; far for sure when its least distance from `mid` (`[F, 3]`) less `span` (`[F]`) less its
    radius is over `sure_cut`, else far when its distance from every anchor `at` (`[F, A, 3]`) less the anchor's
    `reach` (`[A]`) less its radius is over `cut` on every frame. `[n]` bool."""
    p, r = _arr(pos, np.float64, "pos", 3), _arr(rot, np.float64, "rot", 4)
    F, U = p.shape[:2]
    if r.shape != (F, U, 3, 3) or p.shape[2] != 3:
        raise RigError(f"sim_far: pos {p.shape} and rot {r.shape} are not [F, U, 3] and [F, U, 3, 3]")
    cs = np.ascontiguousarray(cols, dtype=np.uint64).reshape(-1)
    n = len(cs)
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(n, 3)
    rd = np.ascontiguousarray(rad, dtype=np.float64).reshape(n)
    md = np.ascontiguousarray(mid, dtype=np.float64).reshape(F, 3)
    sp = np.ascontiguousarray(span, dtype=np.float64).reshape(F)
    a = np.ascontiguousarray(at, dtype=np.float64)
    A = a.shape[1] if a.ndim == 3 else 0
    a = a.reshape(F, A, 3)
    rc = np.ascontiguousarray(reach, dtype=np.float64).reshape(A)
    out = np.zeros(n, np.uint8)
    _check(lib().mkr_rig_sim_far(F, U, p.ctypes.data, r.ctypes.data, n, cs.ctypes.data, pts.ctypes.data,
                                 rd.ctypes.data, md.ctypes.data, sp.ctypes.data, A, a.ctypes.data, rc.ctypes.data,
                                 float(cut), float(sure_cut), out.ctypes.data))
    return out.astype(bool)


def sim_quats(rot, cols) -> np.ndarray:
    """The sim stage's source quaternions on all cores (`sim._quats`' numbers): for each column of `cols` of `rot`
    (`[F, U, 3, 3]`), its unit quaternions w x y z on every frame, sign-continuous along the frames: `[k, F, 4]`."""
    r = _arr(rot, np.float64, "rot", 4)
    F, U = r.shape[:2]
    if r.shape[2:] != (3, 3):
        raise RigError(f"sim_quats: rot {r.shape} is not [F, U, 3, 3]")
    cs = np.ascontiguousarray(cols, dtype=np.uint64).reshape(-1)
    out = np.empty((len(cs), F, 4))
    _check(lib().mkr_rig_sim_quats(F, U, r.ctypes.data, len(cs), cs.ctypes.data, out.ctypes.data))
    return out


def parent_matrix_f32(armature, bone_matrix, bone_length, bone_relative=False, bone_matrix_local=None) -> np.ndarray:
    """The frame a bone puts its children in (before their `matrix_parent_inverse`), Blender's 32-bit bits: the
    armature object's `matrix_world` · the posed bone at its tail (`pose_bone.matrix` with `translation + Y ·
    length`), or with `use_relative_parent` · (`pose_bone.matrix` · inverse(`bone.matrix_local`)). Matrices `[4, 4]`
    or `[n, 4, 4]` (Blender's float32 values), the rest one or per bone; returns float32 of the same shape. A
    BONE-parented child's `matrix_local` is then `inverse_f32(P) @ matrix_world` (Blender's product)."""
    arm = np.asarray(armature, np.float64)
    one = arm.size == 16
    arm = np.ascontiguousarray(arm.reshape(-1, 16))
    n = len(arm)
    bm = np.ascontiguousarray(np.broadcast_to(np.asarray(bone_matrix, np.float64).reshape(-1, 16), (n, 16)))
    bl = np.ascontiguousarray(np.broadcast_to(np.asarray(bone_length, np.float64).reshape(-1), (n,)))
    br = np.ascontiguousarray(np.broadcast_to(np.asarray(bone_relative, bool).reshape(-1), (n,)).astype(np.uint8))
    bml = None if bone_matrix_local is None else np.ascontiguousarray(
        np.broadcast_to(np.asarray(bone_matrix_local, np.float64).reshape(-1, 16), (n, 16)))
    if br.any() and bml is None:
        raise RigError("parent_matrix_f32: use_relative_parent needs bone_matrix_local")
    out = np.empty((n, 4, 4), np.float32)
    _check(lib().mkr_rig_parent_matrix_f32(n, arm.ctypes.data, bm.ctypes.data, bl.ctypes.data, br.ctypes.data,
                                           None if bml is None else bml.ctypes.data, out.ctypes.data))
    return out[0] if one else out
