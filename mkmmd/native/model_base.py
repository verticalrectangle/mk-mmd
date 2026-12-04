"""The handles' common machinery: a struct read and written by Blender's names over its scene-file record, the lists
of a scene (by name, by index, `in`, `get`), ID properties (`ob["k"]`) with their UI data, and the minimal `bl_rna`
the build's reflection reads."""

import re

import numpy as np

from .model_rna import (
    Computed, NotInScene, NotModelled, array, array_out, num_in, num_out, scalar, stored_array, table, wrap,
)

EULER = {"XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"}
# a dynamic enum whose items depend on another property of the same struct: the one it follows
DYNAMIC_FOLLOWS = {"look": "view_transform", "length_unit": "system", "mass_unit": "system", "time_unit": "system",
                   "temperature_unit": "system"}
# A unit system set: its units as Blender resets them, whatever they were (recorded: tests/data/
# native_model_colour_units.json)
UNITS_OF_SYSTEM = {"METRIC": ("METERS", "KILOGRAMS", "SECONDS", "KELVIN"),
                   "IMPERIAL": ("FEET", "POUNDS", "SECONDS", "KELVIN"), "NONE": ("ADAPTIVE", "ADAPTIVE", "SECONDS", "")}


class Struct:
    """A thing of the scene by Blender's names, over its record (a dict of the scene file).

    Names a subclass defines (properties, methods) answer first; the rest come from the RNA table: a property of the
    type reads the record (`TOP`: kept at the record's top level; the generic dict `PROPS`, or the record itself when
    `PROPS` is None) and a write is checked, clamped and stored in both. Float arrays are kept as float64 numpy arrays
    handed out as `xf` values over them (in-place writes go through; stored in 32 bits on `Scene.write`)."""

    __slots__ = ("_sc", "_rec", "_arr")
    STRUCT = None
    TOP = frozenset()
    PROPS = "props"
    COMPUTED = {}
    REFUSED = {}  # name -> why: what the model does not hold
    KEYS = False  # a write to it is a write of keys (no `before_read`)
    HOOKED = True  # a read of it calls `before_read` (False: nothing of it is written back by a frame change)

    def __init__(self, sc, rec):
        object.__setattr__(self, "_sc", sc)
        object.__setattr__(self, "_rec", rec)
        object.__setattr__(self, "_arr", None)

    # the type
    def _struct(self):
        return self.STRUCT

    def _schema(self):
        return table().props(self._struct())

    def _gen(self):
        return self._rec if self.PROPS is None else self._rec.get(self.PROPS)

    def _order(self, name):
        return "XYZ"

    def _tkey(self):
        """The kind of thing in rna_defaults.json's templates (for its own enum items), or None."""
        return None

    def _what(self, name):
        return f"{self._struct()}.{name}"

    def __repr__(self):
        n = self._rec.get("name") if isinstance(self._rec, dict) else None
        return f"<native {self._struct()} {n!r}>" if n is not None else f"<native {self._struct()}>"

    # reads
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self._get(name)

    def _get(self, name):
        if self.HOOKED and self._sc.before_read is not None:
            self._sc._reading(self._rec, attr=name)
        if name in self.COMPUTED:
            raise Computed(self._what(name), self.COMPUTED[name])
        if name in self.REFUSED:
            raise NotModelled(self._what(name), self.REFUSED[name])
        props = self._schema()
        p = props.get(name) if props is not None else None
        if self._arr is not None and name in self._arr:
            a = self._arr[name]
            self._sc._watch(a, self._rec, self._sc.KEPT)  # handed out again: watched again
            return wrap(p, a, self._order(name))
        raw, found = self._raw(name)
        if not found:
            if p is None:
                raise AttributeError(f"'{self._struct()}' object has no attribute '{name}'")
            raise NotInScene(self._what(name))
        return self._decode(name, p, raw)

    def _raw(self, name):
        rec = self._rec
        if name in self.TOP and name in rec:
            return rec[name], True
        g = self._gen()
        if g is not None and name in g:
            return g[name], True
        return None, False

    def _decode(self, name, p, raw):
        t = p["type"] if p is not None else None
        if t == "POINTER":
            if raw is None:
                return None
            if isinstance(raw, dict) and "id_type" in raw:
                return self._sc._idref(raw)
            return self._sc._handle(raw, Nested, p["fixed_type"])
        if t == "COLLECTION":
            return [self._sc._handle(x, Nested, p["fixed_type"]) for x in raw]
        if t == "ENUM":
            return set(raw) if p.get("flag") else raw
        if isinstance(raw, list) and t in ("FLOAT", "INT", "BOOLEAN", None):
            if t is None and not all(isinstance(x, (int, float, str)) for x in raw):
                return raw
            a = stored_array(p, raw)
            self._keep(name, a)
            return wrap(p, a, self._order(name))
        if t == "FLOAT" or (t is None and isinstance(raw, str) and raw in ("inf", "-inf", "nan")):
            return num_in(raw)
        if t is None and isinstance(raw, dict):
            return self._sc._handle(raw, Nested, None)
        return raw

    def _keep(self, name, a):
        if self._arr is None:
            object.__setattr__(self, "_arr", {})
        self._arr[name] = a
        self._sc._kept.add(self)
        self._sc._watch(a, self._rec, self._sc.KEPT)

    # writes
    def __setattr__(self, name, v):
        self._sc._changed(self._rec, keys=self.KEYS)  # every write a change (Scene.generation); a refused one too
        if hasattr(type(self), name):
            object.__setattr__(self, name, v)  # a property of the class (its setter), or refused by Python
            return
        self._set(name, v)

    def _set(self, name, v):
        if name in self.COMPUTED:
            raise Computed(self._what(name), self.COMPUTED[name])
        if name in self.REFUSED:
            raise NotModelled(self._what(name), self.REFUSED[name])
        props = self._schema()
        if props is None:
            raise NotModelled(self._what(name), "no RNA table for this type: writes refused")
        p = props.get(name)
        if p is None:
            raise AttributeError(f"'{self._struct()}' object has no attribute '{name}'")
        if p.get("readonly"):
            raise AttributeError(f'bpy_struct: attribute "{name}" from "{self._struct()}" is read-only')
        t = p["type"]
        if t in ("FLOAT", "INT", "BOOLEAN") and p.get("length"):
            a = array(self._struct(), name, p, v)
            kept = self._arr.get(name) if self._arr is not None else None
            if kept is not None:
                kept[...] = a
            else:
                self._keep(name, a.copy())
            self._store(name, array_out(p, a))
        elif t == "POINTER":
            if not p.get("id"):
                raise AttributeError(f'bpy_struct: attribute "{name}" from "{self._struct()}" is read-only')
            self._store(name, self._sc._idref_of(v, p["fixed_type"], f"{self._struct()}.{name}"))
        elif t == "COLLECTION":
            raise AttributeError(f'bpy_struct: attribute "{name}" from "{self._struct()}" is read-only')
        else:
            k = self._tkey()
            items = table().enums(k).get(name) if k else None
            if t == "ENUM" and p.get("dynamic"):
                items = self._dynamic(name) or items
            x = scalar(self._struct(), name, p, v, items)
            old = self._raw(name)[0] if t == "ENUM" else None
            self._store(name, num_out(x) if t == "FLOAT" else x)
            if name in DYNAMIC_FOLLOWS.values() and (x != old or name == "system"):
                self._follow(name, old, x)

    def _dynamic(self, name):
        """The items an enum Blender computes at run time takes here (rna_defaults.json `dynamic_enums`): a list, or
        by the value of the property it follows (a look by its view transform, a unit by its system)."""
        d = table().dynamic.get(f"{self._struct()}.{name}")
        if isinstance(d, dict):
            on = DYNAMIC_FOLLOWS.get(name)
            return d.get(self._raw(on)[0]) if on else None
        return d

    def _follow(self, name, old, new):
        """A property others' items follow changed: theirs follow it (a look across a view transform, recorded:
        rna_defaults.json `rules.colour.look_after_transform`: the look of the same name under the new transform,
        `Standard` 'Very High Contrast' -> `AgX` 'AgX - Very High Contrast', a look the new transform has by its
        own name kept, one it lacks 'None': tests/data/native_model_colour_units.json); a unit system set resets
        its units (UNITS_OF_SYSTEM)."""
        if name == "system" and new in UNITS_OF_SYSTEM:
            for dep, unit in zip(("length_unit", "mass_unit", "time_unit", "temperature_unit"), UNITS_OF_SYSTEM[new]):
                if self._raw(dep)[1]:
                    self._store(dep, unit)
            return
        for dep, on in DYNAMIC_FOLLOWS.items():
            if on != name or dep not in (self._schema() or {}):
                continue
            items = self._dynamic(dep)
            raw, found = self._raw(dep)
            if not items or not found or raw in items:
                continue
            base = raw.split(" - ", 1)[1] if old and raw.startswith(f"{old} - ") else raw
            for cand in (f"{new} - {base}", base):
                if cand in items:
                    self._store(dep, cand)
                    break
            else:
                self._store(dep, items[0])

    def _store(self, name, raw):
        """Stores a checked value as the scene file keeps it, everywhere the record keeps it."""
        rec = self._rec
        if name in self.TOP:
            rec[name] = raw
        g = self._gen()
        if g is not None:
            g[name] = raw

    def _flush(self):
        """Kept arrays (in-place writes) back into the record."""
        if not self._arr:
            return
        props = self._schema() or {}
        for name, a in self._arr.items():
            self._store(name, array_out(props.get(name), a))

    # reflection
    @property
    def bl_rna(self):
        return RnaStruct(self._struct())

    @property
    def rna_type(self):
        return RnaStruct(self._struct())

    def as_pointer(self):
        return id(self._rec)

    def path_resolve(self, path, coerce=True):
        return resolve(self, path)


class Nested(Struct):
    """A settings struct nested in a record (a camera's `dof`, a modifier's settings), the record its own dict."""

    __slots__ = ("_type",)
    PROPS = None

    def __init__(self, sc, rec, struct):
        super().__init__(sc, rec)
        object.__setattr__(self, "_type", struct)

    def _struct(self):
        return self._type or "struct"


# --- reflection --------------------------------------------------------------------------------------------------

class RnaProp:
    __slots__ = ("identifier", "_p")

    def __init__(self, name, p):
        self.identifier = name
        self._p = p

    def __getattr__(self, k):
        p = self._p
        if k == "type":
            return p["type"]
        if k == "is_readonly":
            return p.get("readonly", False)
        if k == "array_length":
            return p.get("length", 0) if p["type"] in ("INT", "FLOAT", "BOOLEAN") else 0
        if k == "is_enum_flag":
            return p.get("flag", False)
        if k == "enum_items":
            return [RnaItem(i, e) for i, e in enumerate(p.get("items", ()))]
        if k == "subtype":
            return p.get("subtype", "NONE")
        if k in ("hard_min", "hard_max"):
            return num_in(p["range"][0 if k == "hard_min" else 1])
        if k == "fixed_type":
            return RnaStruct(p["fixed_type"]) if "fixed_type" in p else None
        raise AttributeError(k)


class RnaItem:
    __slots__ = ("identifier", "value")

    def __init__(self, value, identifier):
        self.identifier = identifier
        self.value = value


class RnaStruct:
    """`bl_rna` as far as the table knows it: `identifier`, `properties` (iterable, by name), `base`."""

    __slots__ = ("identifier",)

    def __init__(self, name):
        self.identifier = name

    @property
    def properties(self):
        s = table().props(self.identifier) or {}
        return Coll([RnaProp(k, p) for k, p in s.items()], key=lambda x: x.identifier)

    @property
    def functions(self):
        return Coll([], key=lambda x: x.identifier)

    @property
    def base(self):
        s = table().schemas.get(self.identifier)
        b = s and s.get("base")
        return RnaStruct(b) if b else None


# --- lists -------------------------------------------------------------------------------------------------------

class Coll:
    """A read-only list of handles with Blender's collection access: `[i]`, `[name]`, `get`, `in`, `keys`, `find`."""

    __slots__ = ("_items", "_key")

    def __init__(self, items, key=lambda x: x.name):
        self._items = items
        self._key = key

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer, slice)):
            return self._items[k]
        for x in self._items:
            if self._key(x) == k:
                return x
        raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def __contains__(self, k):
        if isinstance(k, str):
            return any(self._key(x) == k for x in self._items)
        return any(x is k for x in self._items)

    def keys(self):
        return [self._key(x) for x in self._items]

    def values(self):
        return list(self._items)

    def items(self):
        return [(self._key(x), x) for x in self._items]

    def find(self, k):
        for i, x in enumerate(self._items):
            if self._key(x) == k:
                return i
        return -1


class RecList:
    """A live list of a record's things (a stack, a track's strips): handles made on access, Blender's lookups."""

    __slots__ = ("_sc", "_recs", "_cls", "_args")

    def __init__(self, sc, recs, cls, *args):
        self._sc = sc
        self._recs = recs
        self._cls = cls
        self._args = args

    def _h(self, rec):
        return self._sc._handle(rec, self._cls, *self._args)

    def __len__(self):
        return len(self._recs)

    def __iter__(self):
        return (self._h(r) for r in list(self._recs))

    def _find(self, k):
        """The index of the first record named `k`, or -1: a name index per list, kept by the scene and checked on
        use (the list's length, the name at the index found; rebuilt on a miss or a mismatch)."""
        recs = self._recs
        c = self._sc._rl_names.get(id(recs))
        if c is not None and c[0] is recs and c[1] == len(recs):
            i = c[2].get(k, -1)
            if i >= 0 and recs[i].get("name") == k:
                return i
        m = {}
        for i, r in enumerate(recs):
            m.setdefault(r.get("name"), i)
        self._sc._rl_names[id(recs)] = (recs, len(recs), m)
        return m.get(k, -1)

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return self._h(self._recs[k])
        if isinstance(k, slice):
            return [self._h(r) for r in self._recs[k]]
        i = self._find(k)
        if i < 0:
            raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')
        return self._h(self._recs[i])

    def get(self, k, default=None):
        i = self._find(k)
        return default if i < 0 else self._h(self._recs[i])

    def __contains__(self, k):
        if isinstance(k, str):
            return self._find(k) >= 0
        return isinstance(k, Struct) and any(r is k._rec for r in self._recs)

    def keys(self):
        return [r.get("name") for r in self._recs]

    def values(self):
        return list(self)

    def items(self):
        return [(r.get("name"), self._h(r)) for r in self._recs]

    def find(self, k):
        return self._find(k)

    def _index(self, h, what):
        for i, r in enumerate(self._recs):
            if r is h._rec:
                return i
        raise RuntimeError(f"{what}: not in this list")


# --- ID properties -----------------------------------------------------------------------------------------------

class IDArray(list):
    """An array ID property's value (Blender's IDPropertyArray): a list with `to_list`."""

    def to_list(self):
        return list(self)


FLOAT_UI = {"subtype": "NONE", "min": -3.4028234663852886e38, "max": 3.4028234663852886e38,
            "soft_min": -3.4028234663852886e38, "soft_max": 3.4028234663852886e38, "step": 1.0, "precision": 3,
            "default": 0.0}
INT_UI = {"subtype": "NONE", "min": -2147483648, "max": 2147483647, "soft_min": -2147483648,
          "soft_max": 2147483647, "step": 1, "default": 0}


def _kind(v):
    if isinstance(v, bool):
        return "b"
    if isinstance(v, int):
        return "i"
    if isinstance(v, float):
        return "f"
    if isinstance(v, str):
        return "s"
    if isinstance(v, list):
        if v and all(isinstance(x, bool) for x in v):
            return "ba"
        return "fa" if any(isinstance(x, float) for x in v) else "ia"
    return "g"


def _idp_in(v, what):
    """A value written to an ID property, as the scene file keeps it (doubles, ints, bools, strings, arrays, groups)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return num_out(v)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return {str(k): _idp_in(x, what) for k, x in v.items()}
    if isinstance(v, Struct) and getattr(type(v), "ID_TYPE", None):
        return {"id_type": type(v).ID_TYPE, "name": v.name}
    if v is None:
        raise TypeError(f"{what}: an ID property cannot be None")
    a = np.asarray(v)
    if a.ndim == 1 and a.dtype.kind in "biuf":
        if a.dtype.kind == "b":
            return [bool(x) for x in a.tolist()]
        if a.dtype.kind == "f":
            return [num_out(x) for x in a.tolist()]
        return [int(x) for x in a.tolist()]
    if isinstance(v, (list, tuple)):
        return [_idp_in(x, what) for x in v]
    raise TypeError(f"{what}: a {type(v).__name__} is not an ID property value")


def _idp_out(raw, sc):
    if isinstance(raw, list):
        return IDArray(num_in(x) if isinstance(x, str) else x for x in raw)
    if isinstance(raw, dict):
        if "id_type" in raw and "name" in raw and len(raw) <= 3:
            return sc._idref(raw)
        return raw
    if isinstance(raw, str) and raw in ("inf", "-inf", "nan"):
        return raw  # a string property; a float's non-finite values come back through num_in only in arrays
    return raw


class UI:
    """`id_properties_ui(name)`: `update(**kw)`, `as_dict()`, `clear()`. Kept beside the record (the scene's
    `_custom_ui`: the dump has no such field; the scene file's `custom_ranges` and `custom_defaults` follow `min`,
    `max` and `default`)."""

    __slots__ = ("_sc", "_rec", "_k")

    def __init__(self, sc, rec, k):
        self._sc = sc
        self._rec = rec
        self._k = k

    def as_dict(self):
        ui = self._sc._custom_ui.get(id(self._rec), {}).get(self._k)
        if ui is not None:
            return dict(ui)
        v = self._rec["custom"][self._k]
        kind = _kind(v)
        if kind in ("f", "fa"):
            d = dict(FLOAT_UI)
        elif kind in ("i", "ia"):
            d = dict(INT_UI)
        elif kind == "b":
            d = {"subtype": "NONE", "default": False}
        elif kind == "s":
            d = {"subtype": "NONE", "default": ""}
        else:
            raise TypeError(f"'{self._k}': no UI data for this property type")
        rng = self._rec.get("custom_ranges", {}).get(self._k)
        if rng is not None:
            d["min"], d["max"] = num_in(rng[0]), num_in(rng[1])
        if self._k in self._rec.get("custom_defaults", {}):
            d["default"] = self._rec["custom_defaults"][self._k]
        return d

    def update(self, **kw):
        self._sc._changed(self._rec)
        d = self.as_dict()
        d.update(kw)
        if "min" in d and "soft_min" in d and "soft_min" not in kw:  # the soft range kept inside the hard one
            d["soft_min"] = max(d["soft_min"], d["min"])
        if "max" in d and "soft_max" in d and "soft_max" not in kw:
            d["soft_max"] = min(d["soft_max"], d["max"])
        self._sc._custom_ui.setdefault(id(self._rec), {})[self._k] = d
        if "min" in d and "max" in d:
            self._rec.setdefault("custom_ranges", {})[self._k] = [num_out(d["min"]) if isinstance(d["min"], float)
                                                                   else d["min"],
                                                                   num_out(d["max"]) if isinstance(d["max"], float)
                                                                   else d["max"]]
        if "default" in d:
            self._rec.setdefault("custom_defaults", {})[self._k] = d["default"]

    def clear(self):
        self._sc._changed(self._rec)
        self._sc._custom_ui.get(id(self._rec), {}).pop(self._k, None)


class IDProps:
    """`thing["k"]` on a record with `custom` (and the dump's `custom_ranges`, `custom_defaults`). A write does not
    clamp (Blender's does not either: the ranges are for animation); a new numeric property gets Blender's UI data
    (the full float or int range, default 0)."""

    __slots__ = ()

    def _custom(self):
        if self._sc.before_read is not None:
            self._sc._reading(self._rec, attr="custom")
        c = self._rec.get("custom")
        if c is None:
            c = self._rec["custom"] = {}
        return c

    def __getitem__(self, k):
        c = self._custom()
        if k not in c:
            raise KeyError(f'bpy_struct[key]: key "{k}" not found')
        return _idp_out(c[k], self._sc)

    def __setitem__(self, k, v):
        if not isinstance(k, str):
            raise TypeError("bpy_struct[key] = val: only strings are allowed as keys of ID properties")
        self._sc._changed(self._rec)
        c = self._custom()
        raw = _idp_in(v, f"{self._what(k)}")
        old = c.get(k)
        c[k] = raw
        if old is not None and _kind(old) == _kind(raw):
            return
        rec = self._rec
        ranges = rec.setdefault("custom_ranges", {})
        defaults = rec.setdefault("custom_defaults", {})
        ui = self._sc._custom_ui.get(id(rec), {})
        kind = _kind(raw)
        num = {"f": float, "fa": float, "i": int, "ia": int}
        if old is not None and _kind(old) in num and kind in num:  # a number becomes another: its UI data converted
            conv = (lambda x: num_out(float(num_in(x)))) if num[kind] is float else (lambda x: int(num_in(x)))
            if k in ranges:
                ranges[k] = [conv(x) for x in ranges[k]]
            if k in defaults and not isinstance(defaults[k], list):
                defaults[k] = conv(defaults[k])
            if k in ui:
                d = ui[k]
                for f in ("min", "max", "soft_min", "soft_max", "default"):
                    if f in d and not isinstance(d[f], list):
                        d[f] = num_in(conv(d[f]))
                d["step"] = 1 if num[kind] is int else 1.0
                if num[kind] is int:
                    d.pop("precision", None)
                else:
                    d.setdefault("precision", 3)
            return
        ranges.pop(k, None)
        defaults.pop(k, None)
        ui.pop(k, None)
        if kind in ("f", "fa"):
            ranges[k] = [FLOAT_UI["min"], FLOAT_UI["max"]]
            defaults[k] = 0.0
        elif kind in ("i", "ia"):
            ranges[k] = [INT_UI["min"], INT_UI["max"]]
            defaults[k] = 0
        elif kind == "b":
            defaults[k] = False
        elif kind == "s":
            defaults[k] = ""

    def __delitem__(self, k):
        self._sc._changed(self._rec)
        c = self._custom()
        if k not in c:
            raise KeyError(f'bpy_struct[key]: key "{k}" not found')
        del c[k]
        for d in ("custom_ranges", "custom_defaults"):
            self._rec.get(d, {}).pop(k, None)
        self._sc._custom_ui.get(id(self._rec), {}).pop(k, None)

    def __contains__(self, k):
        return k in self._custom()

    def get(self, k, default=None):
        c = self._custom()
        return _idp_out(c[k], self._sc) if k in c else default

    def pop(self, k, *default):
        if k in self._custom():
            v = self[k]
            del self[k]
            return v
        if default:
            return default[0]
        raise KeyError(k)

    def keys(self):
        return list(self._custom().keys())

    def values(self):
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def id_properties_ui(self, k):
        if k not in self._custom():
            raise KeyError(f'Property "{k}" not found')
        return UI(self._sc, self._rec, k)


PATH = re.compile(r'\.?([A-Za-z_]\w*)|\[("(?:[^"\\]|\\.)*"|-?\d+)\]')


def resolve(h, path):
    """`path_resolve` on the model's handles: names, `["key"]` and `[i]` (a property's value as its getter gives it)."""
    pos, v = 0, h
    while pos < len(path):
        m = PATH.match(path, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"Struct.path_resolve: path \"{path}\" not found")
        if m[1] is not None:
            v = getattr(v, m[1])
        elif m[2].startswith('"'):
            v = v[m[2][1:-1].replace('\\"', '"').replace("\\\\", "\\")]
        else:
            v = v[int(m[2])]
        pos = m.end()
    return v


def _subject(self, *a, **k):
    """What a change made by a method of a list or handle touches: its list of records, else its record."""
    r = getattr(self, "_recs", None)
    return r if r is not None else self._rec


def mutating(cls, *names, subject=_subject, keys=False):
    """Each named method of `cls` counts as a change of the scene (`Scene.generation`, `Scene.changes_since`),
    logged before it runs (`keys`: a write of keys, which does not call `before_read`) on what `subject(self, *args)`
    names (a record, a list of records, or a tuple of them); a
    handle it returns is filed under the same datablock."""
    for n in names:
        f = getattr(cls, n)

        def bump(self, *a, _f=f, **k):
            sub = subject(self, *a, **k)
            self._sc._changed(*(sub if isinstance(sub, tuple) else (sub,)), keys=keys)
            r = _f(self, *a, **k)
            if isinstance(r, Struct):
                self._sc._adopt(r._rec, sub[0] if isinstance(sub, tuple) else sub)
            return r

        bump.__name__ = bump.__qualname__ = n
        bump.__doc__ = f.__doc__
        setattr(cls, n, bump)
