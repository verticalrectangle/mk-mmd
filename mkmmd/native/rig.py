"""mkr-rig in-process: the scene evaluator and F-curves through its C interface (`mkr/mkr-rig/src/cabi.rs`).

The library is `libmkr_rig.so` (`cargo build --release -p mkr-rig --features cabi`), found by the environment
variable `MK_RIG_LIB`, else in the repository's `mkr/target/release/`. ctypes and numpy only: it loads in Blender's
Python too. Every failure of the library raises `RigError` with its message.

    sc = rig.open("scenes/x")                     # a scene file's folder
    sc = rig.open_parts(json_bytes, keys)         # or the structure's text and the key arrays (borrowed, no copy)
    s = sc.sampler(objects=[...], armatures={"Rig": None}, shape_keys=[...], hide_render=[...], slots=[...])
    out = s.sample(frames)                        # {"objects": [F, N, 4, 4], "bones": {"Rig": [F, B, 4, 4]}, ...}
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


def lib() -> C.CDLL:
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
    L.mkr_rig_last_error.restype = C.c_char_p
    sig = {
        "mkr_rig_open": [_P, _SZ, _P],
        "mkr_rig_open_parts": [_P, _SZ, _P, _SZ, _P, _P, _P, _SZ, _P, _P, _SZ, _P],
        "mkr_rig_sampler": [_P, _P, _SZ, C.c_bool, _P],
        "mkr_rig_sample": [_P, _P, _SZ, _P, _P, _SZ],
        "mkr_rig_curves_eval": [_SZ, _P, _P, _P, _P, _P, _P, _P, _P, _P, _SZ, _P, _SZ],
        "mkr_rig_curve_eval": [_SZ, _P, _P, _P, _P, C.c_uint8, C.c_uint8, _P, _SZ, _P],
    }
    for name, args in sig.items():
        f = getattr(L, name)
        f.argtypes = args
        f.restype = C.c_int32
    for name in ("mkr_rig_scene_free", "mkr_rig_sampler_free"):
        getattr(L, name).argtypes = [_P]
        getattr(L, name).restype = None
    L.mkr_rig_sampler_info.argtypes = [_P]
    L.mkr_rig_sampler_info.restype = C.c_char_p
    _lib = L
    return L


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

    def __init__(self, handle: int, keep: tuple = ()):
        self._h = handle
        self._keep = keep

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


def open(directory) -> Scene:  # noqa: A001 (the module's verb)
    """The scene file in `directory` (`scene.json` and its arrays)."""
    d = _text(os.fspath(directory))
    out = C.c_void_p()
    _check(lib().mkr_rig_open(d, len(d), C.byref(out)))
    return Scene(out.value)


def open_parts(scene_json: bytes | str, keys: dict, directory="") -> Scene:
    """A scene from `scene.json`'s text and its key arrays in memory: `keys` maps `key_frame`, `key_value` (`[N]`
    float32), `key_interp` (`[N]` uint8), `key_ext_f32` (`[M, 7]` float32), `key_ext_u8` (`[M, 3]` uint8). The scene
    borrows them (no copy when they are already C-contiguous of those types; they must not change while it lives)."""
    text = _text(scene_json)
    k = {
        "key_frame": _arr(keys["key_frame"], np.float32, "key_frame", 1),
        "key_value": _arr(keys["key_value"], np.float32, "key_value", 1),
        "key_interp": _arr(keys["key_interp"], np.uint8, "key_interp", 1),
        "key_ext_f32": _arr(keys["key_ext_f32"], np.float32, "key_ext_f32").reshape(-1, 7),
        "key_ext_u8": _arr(keys["key_ext_u8"], np.uint8, "key_ext_u8").reshape(-1, 3),
    }
    for a, b in (("key_value", "key_frame"), ("key_interp", "key_frame"), ("key_ext_u8", "key_ext_f32")):
        if len(k[a]) != len(k[b]):
            raise RigError(f"open_parts: {a} has {len(k[a])} rows, {b} {len(k[b])}")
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
