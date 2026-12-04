"""The native scene model's rules taken from Blender: the RNA table (`rna_defaults.json`, written by
`mkmmd/blender/rna_dump.py`), the checks a write goes through, unique names, and the errors.

Every rule here is Blender 4.2.3's as recorded (`tests/data/native_model.json`):

- a write is checked against the property's type: a float or an integer is clamped to its hard range and a float is
  stored in 32 bits (Blender stores every RNA float of the types the model holds in 32 bits: the table has no `f64`);
  an integer refuses a float and a boolean anything but True/False/0/1 (TypeError); an enum refuses an item it does not
  list (TypeError naming the items); an array refuses a length other than its own (ValueError); an unknown name is an
  AttributeError naming the type, a read-only one an AttributeError;
- names: at most 63 bytes (cut at a character boundary); a taken name becomes `base.NNN` with the lowest number from 1
  that no name of the same base holds (`a.5` holds 5, `a.0001` holds 1), past 999 too (`b.1000`); when the number
  does not fit in 63 bytes the base is cut to leave it room, and that cut name is taken as it is when free (63 `x`
  taken: 59 `x`); an empty name is the kind's default name.
"""

import copy
import json
import math
import os
import re
import string

import numpy as np

try:  # vectors and matrices: mathutils in Blender, the same names outside it
    from mkmmd.scn import xf
except ImportError:  # until `mkmmd.scn.xf` lands: numpy arrays (still views that write through)
    xf = None

TABLE = os.path.join(os.path.dirname(__file__), "rna_defaults.json")
MAX_NAME = 63
FLT_MAX = float(np.finfo(np.float32).max)


class ModelError(Exception):
    """A read or write the native model does not answer."""


class Computed(ModelError):
    """A computed value: the model holds data and never evaluates; the verb named answers it."""

    def __init__(self, what, verb="sc.sample / sc.mesh"):
        super().__init__(f"{what}: computed: use {verb}")


class NotModelled(ModelError, AttributeError):
    """A property or call the native model does not hold (yet). An AttributeError too: `getattr(x, name, default)`
    and `hasattr` take it as absent, as code written for Blender without an add-on does."""

    def __init__(self, what, why="not modelled"):
        super().__init__(f"{what}: {why}")


class NotInScene(ModelError, AttributeError):
    """A property of a thing read from a scene file that the file does not keep (an AttributeError too, as
    NotModelled). A computed value (`Computed`) is not: it stays an error a fallback cannot swallow."""

    def __init__(self, what):
        super().__init__(f"{what}: not in the scene file (docs/native_build.md, 'The scene file': what it keeps)")


# --- the table ---------------------------------------------------------------------------------------------------

KIND_ENUMS = {"owner_space", "instance_type"}


class Table:
    """rna_defaults.json: `schemas[struct]["props"][name]` and `templates[kind]` (`record`, `struct`)."""

    def __init__(self, path=TABLE):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        self.blender = doc["blender"]
        self.schemas = doc["schemas"]
        self.templates = doc["templates"]
        self.rules = doc["rules"]
        self.dynamic = doc.get("dynamic_enums", {})

    def props(self, struct):
        s = self.schemas.get(struct)
        return None if s is None else s["props"]

    def has(self, kind):
        return kind in self.templates

    def enums(self, kind):
        """The enum items an instance of `kind` takes where fewer than its type lists, for the enums whose items
        depend only on the kind (a constraint's owner space on an object, an object kind's instancing, a curve's
        fill follows its dimensions: model_objects.Curve): those depending on its state (a target space on the target's type, a parent type on the parent's)
        keep the type's list."""
        t = self.templates.get(kind)
        e = t.get("enums", {}) if t else {}
        return {k: v for k, v in e.items() if k in KIND_ENUMS}

    def struct(self, kind):
        return self.templates[kind]["struct"]

    def record(self, kind):
        """A new instance's scene-file record (a fresh copy)."""
        try:
            return _json_copy(self.templates[kind]["record"])
        except KeyError:
            raise NotModelled(kind, "no defaults recorded from Blender (mkmmd/blender/rna_dump.py)") from None


def _json_copy(v):
    """A copy of JSON data (dicts, lists, scalars): deepcopy's result without its memo, a few times faster."""
    if isinstance(v, dict):
        return {k: _json_copy(x) if isinstance(x, (dict, list)) else x for k, x in v.items()}
    if isinstance(v, list):
        return [_json_copy(x) if isinstance(x, (dict, list)) else x for x in v]
    return v


_TABLE = None


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = Table()
    return _TABLE


# --- values ------------------------------------------------------------------------------------------------------

def num_in(x):
    """A float of the scene file (non-finite ones are strings) as a Python float."""
    if isinstance(x, str):
        return float(x)
    return x


def num_out(x):
    x = float(x)
    if math.isfinite(x):
        return x
    return "nan" if x != x else ("inf" if x > 0 else "-inf")


def f32(x):
    return float(np.float32(x))


def _tname(v):
    return type(v).__name__


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _is_num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _fail(struct, name, msg, exc=TypeError):
    raise exc(f"bpy_struct: item.attr = val: {struct}.{name} {msg}")


def scalar(struct, name, p, v, items=None):
    """A checked scalar write of property `p` (schema entry) as the scene file stores it; `items`: the enum items
    this instance takes when fewer than its type lists."""
    t = p["type"]
    if t == "BOOLEAN":
        if isinstance(v, (bool, np.bool_)) or (_is_int(v) and v in (0, 1)):
            return bool(v)
        _fail(struct, name, f"expected True/False or 0/1, not {_tname(v)}")
    if t == "INT":
        if isinstance(v, (bool, np.bool_)):
            v = int(v)
        if not _is_int(v):
            _fail(struct, name, f"expected an int type, not {_tname(v)}")
        lo, hi = p["range"]
        return int(min(max(int(v), lo), hi))
    if t == "FLOAT":
        if not (_is_num(v) or isinstance(v, (bool, np.bool_))):
            _fail(struct, name, f"expected a float type, not {_tname(v)}")
        x = float(v)
        if x == x:
            lo, hi = p["range"]
            x = min(max(x, num_in(lo)), num_in(hi))
        return x if p.get("f64") else f32(x)
    if t == "ENUM":
        items = items or p["items"]
        if p.get("flag"):
            if not isinstance(v, (set, frozenset, list, tuple)) or any(e not in items for e in v):
                raise TypeError(f"bpy_struct: item.attr = val: {struct}.{name} enum flag {v!r} not in {tuple(items)}")
            return sorted(v)
        if not isinstance(v, str):
            _fail(struct, name, f"expected a string enum, not {_tname(v)}")
        if v not in items:
            raise TypeError(f'bpy_struct: item.attr = val: enum "{v}" not found in {tuple(items)}')
        return v
    if t == "STRING":
        if not isinstance(v, str):
            _fail(struct, name, f"expected a string type, not {_tname(v)}")
        n = p.get("length", 0)
        return clip(v, n - 1) if n else v
    raise NotModelled(f"{struct}.{name}", f"a {t} write")


def array(struct, name, p, v):
    """A checked array write as a float64 / int64 / bool numpy array of the property's shape."""
    shape = tuple(p.get("dims") or (p["length"],))
    a = np.asarray(v)
    if a.shape != shape:
        if a.ndim == 0 or a.shape[0] != shape[0] or (len(shape) == 1 and a.ndim != 1):
            got = a.shape[0] if a.ndim else 0
            raise ValueError(f"bpy_struct: item.attr = val: sequences of dimension 0 should contain {shape[0]} items, "
                             f"not {got}")
        raise ValueError(f"bpy_struct: item.attr = val: {struct}.{name} expects shape {shape}, not {a.shape}")
    t = p["type"]
    if t == "FLOAT":
        if a.dtype.kind not in "fiub":
            _fail(struct, name, f"expected floats, not {a.dtype}")
        lo, hi = num_in(p["range"][0]), num_in(p["range"][1])
        x = np.clip(a.astype(np.float64), lo, hi)
        return x if p.get("f64") else x.astype(np.float32).astype(np.float64)
    if t == "INT":
        if a.dtype.kind not in "iub":
            _fail(struct, name, f"expected an int type, not {a.dtype}")
        return np.clip(a.astype(np.int64), p["range"][0], p["range"][1])
    if t == "BOOLEAN":
        if a.dtype.kind not in "biu" or (a.dtype.kind != "b" and ((a != 0) & (a != 1)).any()):
            _fail(struct, name, "expected True/False or 0/1")
        return a.astype(bool)
    raise NotModelled(f"{struct}.{name}", f"a {t} array write")


def stored_array(p, raw):
    """The scene file's flat list as the numpy array a handle keeps (float64 / int64 / bool, the property's shape)."""
    shape = tuple(p.get("dims") or (p["length"],)) if p else (len(raw),)
    if int(np.prod(shape)) != len(raw):  # a dynamic array (its length the instance's): as stored
        shape = (len(raw),)
    t = p["type"] if p else "FLOAT"
    if t == "FLOAT":
        a = np.array([num_in(x) for x in raw], np.float64)
    elif t == "INT":
        a = np.array(raw, np.int64)
    else:
        a = np.array(raw, bool)
    return a.reshape(shape)


def array_out(p, a):
    """A kept array back as the scene file's flat list (floats in 32 bits)."""
    t = p["type"] if p else "FLOAT"
    if t == "FLOAT":
        x = a.reshape(-1)
        if not (p and p.get("f64")):
            x = x.astype(np.float32).astype(np.float64)
        return [num_out(e) for e in x.tolist()]
    if t == "INT":
        return [int(e) for e in a.reshape(-1).tolist()]
    return [bool(e) for e in a.reshape(-1).tolist()]


VECTOR_SUBTYPES = {"TRANSLATION", "DIRECTION", "VELOCITY", "ACCELERATION", "XYZ", "XYZ_LENGTH", "COORDINATES"}


def wrap(p, a, order="XYZ"):
    """A kept float array as Blender hands it out: a mathutils-like value over it (writes go through)."""
    if xf is None or p is None or p["type"] != "FLOAT":
        return a
    sub = p.get("subtype")
    if p.get("dims"):
        return xf.Matrix.wrap(a)
    if sub == "QUATERNION" and a.shape == (4,):
        return xf.Quaternion.wrap(a)
    if sub == "EULER" and a.shape == (3,):
        return xf.Euler.wrap(a, order)
    if sub in VECTOR_SUBTYPES and 2 <= a.shape[0] <= 4:
        return xf.Vector.wrap(a)
    return a


# --- names -------------------------------------------------------------------------------------------------------

_NUM = re.compile(r"^(.*)\.(\d+)$", re.S)
_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def clip(name, nbytes=MAX_NAME):
    b = name.encode("utf-8")
    if len(b) <= nbytes:
        return name
    return b[:nbytes].decode("utf-8", "ignore")


def split(name):
    m = _NUM.match(name)
    return (m[1], int(m[2])) if m else (name, 0)


def order_key(name):
    """Blender's order of a datablock list: by name, ASCII letters folded to lower case (ties in the order made)."""
    return name.translate(_LOWER)


class Names:
    """The names of one namespace (a kind of datablock, a stack) and Blender's rule for a new one."""

    __slots__ = ("taken", "nums")

    def __init__(self, names=()):
        self.taken = {}
        self.nums = {}
        for n in names:
            self.add(n)

    def add(self, name, owner=True):
        self.taken[name] = owner
        b, k = split(name)
        c = self.nums.setdefault(b, {})
        c[k] = c.get(k, 0) + 1

    def drop(self, name):
        del self.taken[name]
        b, k = split(name)
        c = self.nums[b]
        c[k] -= 1
        if not c[k]:
            del c[k]
            if not c:
                del self.nums[b]

    def unique(self, name, default, owner=None):
        """The name a thing asking for `name` gets (`owner`: the thing renamed, whose own name is free to it)."""
        name = clip(name) or default
        if name not in self.taken or (owner is not None and self.taken[name] is owner):
            return name
        base = split(name)[0]
        while True:
            used = self.nums.get(base, {})
            n = 1
            while n in used:
                n += 1
            cand = f"{base}.{n:03d}"
            if len(cand.encode("utf-8")) <= MAX_NAME:
                return cand
            base = clip(base, MAX_NAME - len(f".{n:03d}"))  # no room for the number: the base cut, itself if free
            if base not in self.taken:
                return base


def unique_in(names, name, default):
    """A unique name among a small list of sibling names (a stack's)."""
    return Names(names).unique(name, default)
