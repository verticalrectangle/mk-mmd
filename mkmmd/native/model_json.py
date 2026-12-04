"""Indented JSON at the C encoder's speed: the compact text, then newlines and indents put in by `mkr-rig`'s
`cabi_json` in one pass; byte for byte `json.dumps(obj, indent=indent, ensure_ascii=False)` (checked on the bench's
whole scene.json)."""
import ctypes
import json

import numpy as np

_F = []


def _fns():
    if not _F:
        from . import rig
        L, P, Z = rig.lib(), ctypes.c_void_p, ctypes.c_size_t
        _F.extend([L.bind("mkr_rig_json_indented_len", [P, Z, Z], Z), L.bind("mkr_rig_json_indent", [P, Z, Z, P, Z], Z)])
    return _F


def dumps_indented(obj, indent=1):
    """json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent), byte for byte, as a UTF-8 byte array:
    the C encoder's compact text, then the newlines and indents put in natively."""
    b = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return reindent(b, indent)


def reindent(b, indent=1):
    """Compact JSON bytes `b` indented as `json.dumps(..., indent=indent)` writes them (a uint8 array)."""
    size, write = _fns()
    n = size(b, len(b), indent)
    out = np.empty(n, np.uint8)
    got = write(b, len(b), indent, out.ctypes.data, n)
    assert got == n
    return out
