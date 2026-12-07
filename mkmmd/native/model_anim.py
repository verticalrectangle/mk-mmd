"""Animation in the native scene model: actions and their F-curves, keys (views into the scene file's big arrays until
written, then the curve's own small arrays), F-curve modifiers, animation data, NLA tracks and strips, drivers."""

import numpy as np

from .model_base import RecList, Struct, mutating
from .model_objects import ID, _fill
from .model_rna import Computed, NotInScene, NotModelled, f32, num_in, num_out, scalar, table, unique_in, wrap

KEYS = "sc.keys"
OWNER_ROOT = {"objects": "OBJECT", "meshes": "MESH", "curves": "CURVE", "armatures": "ARMATURE",
              "cameras": "CAMERA", "lights": "LIGHT", "shape_keys": "KEY", "materials": "MATERIAL",
              "node_groups": "NODETREE", "worlds": "WORLD", "scenes": "SCENE"}


# --- keys --------------------------------------------------------------------------------------------------------

class Own:
    """A written curve's keys: `co`, `hl`, `hr` `[n, 2]`, `bap` `[n, 3]` (back, amplitude, period) float64 holding
    32-bit values; `ip`, `hlt`, `hrt`, `ease` `[n]` uint8 (Blender's enum codes, the scene file's `enums`)."""

    __slots__ = ("co", "hl", "hr", "bap", "ip", "hlt", "hrt", "ease")

    def __init__(self, n=0):
        self.co = np.zeros((n, 2))
        self.hl = np.zeros((n, 2))
        self.hr = np.zeros((n, 2))
        self.bap = np.zeros((n, 3))
        self.ip = np.zeros(n, np.uint8)
        self.hlt = np.zeros(n, np.uint8)
        self.hrt = np.zeros(n, np.uint8)
        self.ease = np.zeros(n, np.uint8)

    def __len__(self):
        return len(self.ip)

    @classmethod
    def from_columns(cls, sc, frame, value, ip, ext_f=None, ext_u=None):
        """A curve's keys from columns (`frame`, `value` 32-bit, `ip` codes; handle rows `[n, 7]`, `[n, 3]` or None:
        the handles at the keys with a new key's types)."""
        o = cls.__new__(cls)
        n = len(ip)
        o.co = np.empty((n, 2))
        o.co[:, 0] = frame
        o.co[:, 1] = value
        o.ip = np.array(ip, np.uint8)
        if ext_f is not None:
            f = np.asarray(ext_f, np.float64)
            o.hl, o.hr, o.bap = f[:, 0:2].copy(), f[:, 2:4].copy(), f[:, 4:7].copy()
            u = np.asarray(ext_u, np.uint8)
            o.hlt, o.hrt, o.ease = u[:, 0].copy(), u[:, 1].copy(), u[:, 2].copy()
        else:
            o.hl, o.hr = o.co.copy(), o.co.copy()
            o.bap = np.zeros((n, 3))
            o.hlt, o.hrt, o.ease = (np.empty(n, np.uint8) for _ in range(3))
            o._defaults(sc, slice(None), co=False)
        return o

    @classmethod
    def from_store(cls, sc, rec):
        s, n = rec["keys"]
        o = cls(n)
        K = sc._keys
        o.co[:, 0] = K["key_frame"][s:s + n]
        o.co[:, 1] = K["key_value"][s:s + n]
        o.ip[:] = K["key_interp"][s:s + n]
        e = rec["ext"]
        if e is not None:
            f = K["key_ext_f32"][e:e + n]
            u = K["key_ext_u8"][e:e + n]
            o.hl[:] = f[:, 0:2]
            o.hr[:] = f[:, 2:4]
            o.bap[:] = f[:, 4:7]
            o.hlt[:], o.hrt[:], o.ease[:] = u[:, 0], u[:, 1], u[:, 2]
        else:  # every key constant or linear: handles not kept (they change nothing); at the keys, as `add` makes
            o.hl[:] = o.co
            o.hr[:] = o.co
            o._defaults(sc, slice(None), co=False)
        return o

    def _defaults(self, sc, sl, co=True):
        t = table().templates["keyframe"]["record"]  # read only: no copy
        c = sc._codes
        if co:
            self.co[sl] = t["co"]
            self.hl[sl] = t["handle_left"]
            self.hr[sl] = t["handle_right"]
            self.ip[sl] = c["interpolation"][t["interpolation"]]
        self.bap[sl] = (t["back"], t["amplitude"], t["period"])
        self.hlt[sl] = c["handle_type"][t["handle_left_type"]]
        self.hrt[sl] = c["handle_type"][t["handle_right_type"]]
        self.ease[sl] = c["easing"][t["easing"]]

    def grow(self, sc, count):
        n = len(self)
        for k in Own.__slots__:
            a = getattr(self, k)
            b = np.zeros((n + count,) + a.shape[1:], a.dtype)
            b[:n] = a
            setattr(self, k, b)
        self._defaults(sc, slice(n, n + count))

    def bap_w(self):
        """`bap`, writable: a curve `write_keys_many` wrote holds a read-only view of the new key's defaults until
        one of its keys' back, amplitude or period is set."""
        if not self.bap.flags.writeable:
            self.bap = self.bap.copy()
        return self.bap

    def take(self, idx):
        for k in Own.__slots__:
            setattr(self, k, getattr(self, k)[idx])

    def ext(self):
        """The handle rows (`key_ext.f32` [n, 7], `key_ext.u8` [n, 3]) or None when every key is constant or linear."""
        if not (self.ip > 1).any():
            return None
        f = np.concatenate([self.hl, self.hr, self.bap], 1).astype(np.float32)
        u = np.stack([self.hlt, self.hrt, self.ease], 1).astype(np.uint8)
        return f, u


class LazyOwn(Own):
    """An `Own` whose handle columns are made on first use: `co` and `ip` set; `_src` = (handle rows [n, 7] float32
    or None, [n, 3] uint8 or None, the defaults (back, amplitude, period), (left type, right type, easing))."""

    __slots__ = ("_src",)
    LAZY = ("hl", "hr", "bap", "hlt", "hrt", "ease")

    def __getattr__(self, k):  # only for a slot not set yet
        if k not in LazyOwn.LAZY:
            raise AttributeError(k)
        ef, eu, bap, types = self._src
        n = len(self.ip)
        if ef is not None:
            f = ef.astype(np.float64)
            self.hl, self.hr, self.bap = f[:, 0:2], f[:, 2:4], f[:, 4:7]
            self.hlt, self.hrt, self.ease = eu[:, 0].copy(), eu[:, 1].copy(), eu[:, 2].copy()
        else:  # no handle rows: the handles at the keys, a new key's types
            self.hl, self.hr = self.co.copy(), self.co.copy()
            self.bap = np.empty((n, 3))
            self.bap[:] = bap
            self.hlt, self.hrt, self.ease = (np.full(n, c, np.uint8) for c in types)
        return object.__getattribute__(self, k)


FLOAT_ATTRS = {"co": ("co", None), "handle_left": ("hl", None), "handle_right": ("hr", None),
               "back": ("bap", 0), "amplitude": ("bap", 1), "period": ("bap", 2)}
ENUM_ATTRS = {"interpolation": ("ip", "interpolation"), "handle_left_type": ("hlt", "handle_type"),
              "handle_right_type": ("hrt", "handle_type"), "easing": ("ease", "easing")}


class KeyPoints:
    """`fcurve.keyframe_points`: `len`, `[i]`, iteration, `add(n)`, `clear()`, `remove(kp)`, `foreach_get` and
    `foreach_set` in Blender's flat layouts (`co` 2 a key; enums as Blender's codes). A curve not written reads
    straight from the scene file's arrays; the first write gives it its own arrays."""

    __slots__ = ("_fc",)

    def __init__(self, fc):
        self._fc = fc

    @property
    def _sc(self):
        return self._fc._sc

    def __len__(self):
        o = self._fc._own_or_none()
        return len(o) if o is not None else self._fc._rec["keys"][1]

    def __getitem__(self, i):
        n = len(self)
        if isinstance(i, slice):
            return [Keyframe(self._fc, j) for j in range(n)[i]]
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"bpy_prop_collection[index]: index {i} out of range, size {n}")
        return Keyframe(self._fc, i)

    def __iter__(self):
        return (Keyframe(self._fc, i) for i in range(len(self)))

    def add(self, count=1):
        self._fc._own().grow(self._fc._sc, int(count))

    def clear(self):
        self._fc._sc._own[id(self._fc._rec)] = Own(0)

    def remove(self, kp, fast=False):
        o = self._fc._own()
        keep = np.ones(len(o), bool)
        keep[kp._i] = False
        o.take(keep)

    def insert(self, *a, **k):
        raise NotModelled("keyframe_points.insert", "write keys with add / foreach_set (sc.key)")

    def foreach_get(self, attr, buf):
        fc = self._fc
        o = fc._own_or_none()
        if o is None and attr in ("co", "interpolation"):  # straight from the big arrays, no copy kept
            s, n = fc._rec["keys"]
            K = fc._sc._keys
            if attr == "co":
                a = np.empty((n, 2))
                a[:, 0] = K["key_frame"][s:s + n]
                a[:, 1] = K["key_value"][s:s + n]
            else:
                a = np.asarray(K["key_interp"][s:s + n])
            _fill(buf, a.reshape(-1), a.size, attr)
            return
        if o is None:
            o = Own.from_store(fc._sc, fc._rec)
        a = _column(o, attr)
        _fill(buf, a.reshape(-1), a.size, attr)

    def foreach_set(self, attr, seq):
        o = self._fc._own()
        n = len(o)
        if attr in FLOAT_ATTRS:
            k, col = FLOAT_ATTRS[attr]
            width = 2 if col is None else 1
            a = np.asarray(seq, np.float64).reshape(-1)
            if a.size != n * width:
                raise RuntimeError(f"internal error setting the array: {attr} takes {n * width} values, not {a.size}")
            a = a.astype(np.float32).astype(np.float64)
            if col is None:
                getattr(o, k)[...] = a.reshape(n, 2)
            else:
                o.bap_w()[:, col] = a
        elif attr in ENUM_ATTRS:
            k, enum = ENUM_ATTRS[attr]
            a = np.asarray(seq).reshape(-1)
            if a.size != n:
                raise RuntimeError(f"internal error setting the array: {attr} takes {n} values, not {a.size}")
            codes = set(self._fc._sc._codes[enum].values())
            bad = set(np.unique(a).tolist()) - codes
            if bad:
                raise TypeError(f"foreach_set('{attr}'): codes {sorted(bad)} are not {enum} codes {sorted(codes)}")
            getattr(o, k)[...] = a.astype(np.uint8)
        else:
            raise NotInScene(f"Keyframe.{attr}")


def _column(o, attr):
    if attr in FLOAT_ATTRS:
        k, col = FLOAT_ATTRS[attr]
        return getattr(o, k) if col is None else o.bap[:, col]
    if attr in ENUM_ATTRS:
        return getattr(o, ENUM_ATTRS[attr][0])
    raise NotInScene(f"Keyframe.{attr}")


class Keyframe(Struct):
    """One key of a curve (its own arrays: reading one gives the curve its own copy, so writes go through)."""

    __slots__ = ("_fc", "_i")
    HOOKED = False
    STRUCT = "Keyframe"
    KEYS = True
    PROPS = None

    def __init__(self, fc, i):
        super().__init__(fc._sc, fc._rec)
        object.__setattr__(self, "_fc", fc)
        object.__setattr__(self, "_i", i)

    def __repr__(self):
        return f"<native Keyframe {self._i} of {self._fc!r}>"

    def _get(self, name):
        o = self._fc._own()
        p = self._schema().get(name)
        if name in FLOAT_ATTRS:
            k, col = FLOAT_ATTRS[name]
            if col is not None:
                return float(o.bap[self._i, col])
            row = getattr(o, k)[self._i]
            self._sc._watch(row, self._fc._rec, self._sc.ROW)  # an in-place write to it is a change (Scene.generation)
            return wrap(p, row)
        if name in ENUM_ATTRS:
            k, enum = ENUM_ATTRS[name]
            return self._sc._names[enum][int(getattr(o, k)[self._i])]
        if p is None:
            raise AttributeError(f"'Keyframe' object has no attribute '{name}'")
        raise NotInScene(f"Keyframe.{name}")

    def _set(self, name, v):
        o = self._fc._own()
        p = self._schema().get(name)
        if name in FLOAT_ATTRS:
            k, col = FLOAT_ATTRS[name]
            if col is None:
                a = np.asarray(v, np.float64)
                if a.shape != (2,):
                    raise ValueError(f"bpy_struct: item.attr = val: sequences of dimension 0 should contain 2 items, "
                                     f"not {a.shape[0] if a.ndim else 0}")
                getattr(o, k)[self._i] = a.astype(np.float32)
            else:
                o.bap_w()[self._i, col] = scalar("Keyframe", name, p, v)
            return
        if name in ENUM_ATTRS:
            k, enum = ENUM_ATTRS[name]
            getattr(o, k)[self._i] = self._sc._codes[enum][scalar("Keyframe", name, p, v)]
            return
        if p is None:
            raise AttributeError(f"'Keyframe' object has no attribute '{name}'")
        raise NotInScene(f"Keyframe.{name}")


# --- curves ------------------------------------------------------------------------------------------------------

class Group:
    """An F-curve's action group, as far as the scene file keeps it: its name."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class FCurve(Struct):
    __slots__ = ()
    HOOKED = False
    STRUCT = "FCurve"
    KEYS = True
    PROPS = None
    COMPUTED = {"evaluate": "sc.curve", "range": KEYS}
    REFUSED = {"sampled_points": "baked samples are kept as linear keys (`sampled`)",
               "convert_to_samples": "not modelled", "convert_to_keyframes": "not modelled",
               "is_valid": "not in the scene file"}

    def _what(self, name):
        return f"F-curve '{self._rec['data_path']}'[{self._rec['array_index']}].{name}"

    def __repr__(self):
        return f"<native FCurve {self._rec['data_path']!r}[{self._rec['array_index']}]>"

    def _own_or_none(self):
        return self._sc._own.get(id(self._rec))

    def _own(self):
        o = self._sc._own.get(id(self._rec))
        if o is None:
            if self._rec.get("sampled"):
                raise NotModelled(self._what("keyframe_points"), "a curve of baked samples has no keyframe points")
            o = self._sc._own[id(self._rec)] = Own.from_store(self._sc, self._rec)
        return o

    @property
    def keyframe_points(self):
        return KeyPoints(self)

    @property
    def is_empty(self):
        return len(self.keyframe_points) == 0

    @property
    def group(self):
        g = self._rec["group"]
        return None if g is None else Group(g)

    @property
    def data_path(self):
        return self._rec["data_path"]

    @data_path.setter
    def data_path(self, v):
        if not isinstance(v, str):
            raise TypeError("FCurve.data_path: a string")
        self._rec["data_path"] = v
        self._sc._fc_index.clear()

    @property
    def array_index(self):
        return self._rec["array_index"]

    @array_index.setter
    def array_index(self, v):
        self._rec["array_index"] = scalar("FCurve", "array_index", self._schema()["array_index"], v)
        self._sc._fc_index.clear()

    @property
    def modifiers(self):
        return FModifiers(self._sc, self._rec["modifiers"], FModifier)

    @property
    def driver(self):
        d = self._sc._driver_of.get(id(self._rec))
        return None if d is None else self._sc._handle(d, Driver)

    def update(self):
        """What Blender's `FCurve.update()` does, through `mkr-rig` (`rig.normalise_keys`, `rig.recalc_handles`):
        the keys sorted by frame and those nearer than 0.01 merged (each kept key takes its source key's value,
        types, interpolation and stored handles, moved with it), then every handle recalculated by its type (FREE
        and ALIGNED keep theirs), with the curve's auto smoothing, extrapolation and whether it is cyclic (its
        first modifier a Cycles one, on, unrestricted, without influence, repeating without a count), stored in 32
        bits."""
        from . import rig
        o = self._own()
        if not len(o):
            return
        src, fr = rig.normalise_keys(o.co[:, 0])
        shift = fr - o.co[src, 0]
        o.take(src)
        o.co[:, 0] = fr
        o.hl[:, 0] += shift
        o.hr[:, 0] += shift
        r = self._rec
        h = rig.recalc_handles(o.co[:, 0], o.co[:, 1], o.hlt, o.hrt, smoothing=r["auto_smoothing"],
                               extrapolation=r["extrapolation"], cyclic=_cyclic(r), handles=np.hstack([o.hl, o.hr]))
        h = h.astype(np.float32).astype(np.float64)
        o.hl[...] = h[:, 0:2]
        o.hr[...] = h[:, 2:4]
        r.pop("recalc_handles", None)

    @property
    def index(self):
        """Its position in the scene file's F-curve table (`doc["fcurves"]`): what `key_columns`, `put_keys`,
        `keys_changed_since` and `changes_since` name it by."""
        return self._sc._fc_map()[id(self._rec)]

    def key_arrays(self):
        """(frame, value, interpolation) of every key: views into the scene file's arrays (float32) for a curve not
        written, the curve's own arrays (float64 holding 32-bit values) once written. No copy."""
        o = self._own_or_none()
        if o is not None:
            out = o.co[:, 0], o.co[:, 1], o.ip[:]
            for v in out:
                v.flags.writeable = False  # read-only views: writes go through keyframe_points
            return out
        s, n = self._rec["keys"]
        K = self._sc._keys
        return K["key_frame"][s:s + n], K["key_value"][s:s + n], K["key_interp"][s:s + n]

def _codes_of(sc, enum, v, n):
    """`v` (a name, a code, or n of either) as n uint8 codes of `enum`; a code that is not one is a TypeError."""
    codes = sc._codes[enum]
    if isinstance(v, str):
        return np.full(n, codes[v], np.uint8)
    if isinstance(v, (int, np.integer)):
        a = np.full(n, v, np.uint8)
    else:
        a = np.asarray(v)
        if a.dtype.kind in "UO":
            a = np.array([codes[x] for x in a.reshape(-1)], np.uint8)
        a = np.ascontiguousarray(np.broadcast_to(a.astype(np.uint8), (n,)))
    ok = np.zeros(256, bool)
    ok[list(codes.values())] = True
    if not ok[a].all():
        bad = sorted(set(a[~ok[a]].tolist()))
        raise TypeError(f"write_keys_many: codes {bad} are not {enum} codes {sorted(set(codes.values()))}")
    return a


def write_keys_many(sc, items):
    """Many curves' keys at once, as `keyframe_points.clear()`, `add(n)`, `foreach_set` of `co`, `interpolation`
    (and the handle types) then `FCurve.update()` on each: `items` = `(fc, frames, values, interp, handle_types)`;
    `interp` a name or code, or one per key; `handle_types` None (a new key's) or a name/code (both sides), or one
    per key, or a pair `(left, right)` of those. One change of the scene; the handles of every curve in one
    `rig.recalc_handles_many`."""
    from . import rig
    if not items:
        return
    t = table().templates["keyframe"]["record"]
    C = sc._codes
    recs = [it[0]._rec for it in items]
    raw_f = [np.asarray(it[1], np.float64).reshape(-1) for it in items]
    lens = [len(f) for f in raw_f]
    starts = np.zeros(len(items) + 1, np.int64)
    starts[1:] = np.cumsum(lens)
    N = int(starts[-1])
    F = np.concatenate(raw_f).astype(np.float32).astype(np.float64) if N else np.zeros(0)  # 32-bit, once
    V = np.concatenate([np.asarray(it[2], np.float64).reshape(-1) for it in items]).astype(np.float32) \
        .astype(np.float64) if N else np.zeros(0)
    ip = np.empty(N, np.uint8)
    hlt = np.full(N, C["handle_type"][t["handle_left_type"]], np.uint8)
    hrt = np.full(N, C["handle_type"][t["handle_right_type"]], np.uint8)
    shifts = {}
    for c, it in enumerate(items):
        s, e = starts[c], starts[c + 1]
        n = e - s
        ip[s:e] = _codes_of(sc, "interpolation", it[3], n)
        if it[4] is not None:
            a, b = it[4] if isinstance(it[4], tuple) else (it[4], it[4])
            hlt[s:e] = _codes_of(sc, "handle_type", a, n)
            hrt[s:e] = _codes_of(sc, "handle_type", b, n)
        # keys sorted and further apart than any merge distance stay as written: no call needed
        if n > 1 and not (np.diff(F[s:e]) > 0.0101).all():
            src, nf = rig.normalise_keys(F[s:e])
            if len(src) != n or not np.array_equal(nf, F[s:e]):
                shifts[c] = (src, nf)
    if shifts:  # keys merged or moved: those curves' columns rebuilt (rare)
        parts = {k: [] for k in ("F", "V", "ip", "hlt", "hrt", "sh")}
        for c in range(len(items)):
            s, e = starts[c], starts[c + 1]
            src, nf = shifts.get(c, (None, None))
            sl = slice(s, e) if src is None else s + src
            parts["F"].append(F[s:e] if src is None else nf)
            parts["sh"].append(np.zeros(e - s) if src is None else nf - F[s + src])
            for k, arr in (("V", V), ("ip", ip), ("hlt", hlt), ("hrt", hrt)):
                parts[k].append(arr[sl])
        lens = [len(f) for f in parts["F"]]
        starts[1:] = np.cumsum(lens)
        N = int(starts[-1])
        F, V, ip, hlt, hrt, sh = (np.concatenate(parts[k]) for k in ("F", "V", "ip", "hlt", "hrt", "sh"))
    co = np.empty((N, 2))
    co[:, 0] = F
    co[:, 1] = V
    H = np.empty((N, 4))  # left frame, value, right frame, value: recalc_handles_many's layout, kept as is
    init = (*t["handle_left"], *t["handle_right"])   # a new key's stored handles (every row is a key of a live curve)
    if shifts:
        H[:, 0:2] = t["handle_left"]
        H[:, 2:4] = t["handle_right"]
        H[:, 0] += sh
        H[:, 2] += sh
    bap = np.broadcast_to(np.array((t["back"], t["amplitude"], t["period"]), np.float64), (N, 3))
    ease = np.full(N, C["easing"][t["easing"]], np.uint8)
    sc._changed(*recs, keys=True)
    live = [i for i, n in enumerate(lens) if n]
    if live:  # every handle comes back rounded to 32 bits (Blender's floats)
        ks = np.zeros(len(live) + 1, np.uint64)
        ks[1:] = np.cumsum([lens[i] for i in live])
        rig.recalc_handles_many(ks, F, V, hlt, hrt, H, smoothing=[recs[i]["auto_smoothing"] for i in live],
                                extrapolation=[recs[i]["extrapolation"] for i in live],
                                cyclic=[_cyclic(recs[i]) for i in live], init=None if shifts else init)
    hl, hr = H[:, 0:2], H[:, 2:4]
    for c, r in enumerate(recs):
        s, e = starts[c], starts[c + 1]
        o = Own.__new__(Own)
        o.co, o.hl, o.hr, o.bap = co[s:e], hl[s:e], hr[s:e], bap[s:e]
        o.ip, o.hlt, o.hrt, o.ease = ip[s:e], hlt[s:e], hrt[s:e], ease[s:e]
        sc._own[id(r)] = o
        r.pop("recalc_handles", None)



def _cyclic(rec):
    """A curve Blender treats as cyclic for its handles: its first modifier Cycles, not muted, without a restricted
    range or influence, repeating (not NONE) on both sides without a count."""
    m = rec["modifiers"]
    if not m:
        return False
    c = m[0]
    return (c.get("type") == "CYCLES" and not c.get("mute") and not c.get("use_restricted_range")
            and not c.get("use_influence") and c.get("mode_before", "NONE") != "NONE"
            and c.get("mode_after", "NONE") != "NONE" and not c.get("cycles_before") and not c.get("cycles_after"))


class FModifier(Struct):
    __slots__ = ()
    HOOKED = False
    PROPS = None

    def _struct(self):
        k = f"fmodifier/{self._rec['type']}"
        return table().struct(k) if table().has(k) else None


class FModifiers(RecList):
    __slots__ = ()

    def new(self, type):
        rec = table().record(f"fmodifier/{type}")
        self._recs.append(rec)
        return self._h(rec)

    def remove(self, m):
        del self._recs[self._index(m, "F-curve modifier")]
        self._sc._forget(m._rec)


class CurveList:
    """F-curves by their table indices (an action's, a strip's): iteration, `[i]`, `find(path, index=0)`."""

    __slots__ = ("_sc", "_idx", "_owner")

    def __init__(self, sc, idx, owner):
        self._sc = sc
        self._idx = idx
        self._owner = owner

    def _h(self, i):
        return self._sc._handle(self._sc._doc["fcurves"][i], FCurve)

    def __len__(self):
        return len(self._idx)

    def __iter__(self):
        return (self._h(i) for i in list(self._idx))

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self._h(i) for i in self._idx[k]]
        return self._h(self._idx[k])

    def find(self, data_path, index=0):
        key = id(self._idx)
        m = self._sc._fc_index.get(key)
        if m is None:
            F = self._sc._doc["fcurves"]
            m = self._sc._fc_index[key] = {}
            for i in self._idx:
                m.setdefault((F[i]["data_path"], F[i]["array_index"]), i)
        i = m.get((data_path, index))
        return None if i is None else self._h(i)


class ActionFCurves(CurveList):
    __slots__ = ()

    def new(self, data_path, index=0, action_group=""):
        if self.find(data_path, index) is not None:
            raise RuntimeError(f"Error: F-Curve '{data_path}[{index}]' already exists in action "
                               f"'{self._owner.name}'\n")
        rec = table().record("fcurve")
        rec["data_path"], rec["array_index"] = data_path, int(index)
        rec["group"] = action_group or None
        i = self._sc._new_fcurve(rec)
        self._idx.append(i)
        self._sc._fc_index.pop(id(self._idx), None)
        return self._h(i)

    def new_many(self, specs):
        """`new` for each `(data_path, index, action_group)` in `specs`, as one change of the scene: the handles in
        that order. A curve already there (or twice in `specs`) is `new`'s error, before any is made."""
        self.find("", 0)  # the (path, index) map built
        have = self._sc._fc_index[id(self._idx)]
        seen = set()
        for p, i, _g in specs:
            k = (p, int(i))
            if k in have or k in seen:
                raise RuntimeError(f"Error: F-Curve '{p}[{i}]' already exists in action '{self._owner.name}'\n")
            seen.add(k)
        sc = self._sc
        recs = []
        for p, i, g in specs:
            rec = table().record("fcurve")
            rec["data_path"], rec["array_index"] = p, int(i)
            rec["group"] = g or None
            recs.append(rec)
        sc._changed(self._owner._rec, *recs, keys=True)
        F = sc._doc["fcurves"]
        out = []
        for rec in recs:
            sc._fc_new[id(rec)] = (rec, sc._gen)
            F.append(rec)
            self._idx.append(len(F) - 1)
            sc._adopt(rec, self._owner._rec)
            out.append(self._h(len(F) - 1))
        sc._fc_index.pop(id(self._idx), None)
        return out

    def remove(self, fc):
        F = self._sc._doc["fcurves"]
        for j, i in enumerate(self._idx):
            if F[i] is fc._rec:
                del self._idx[j]
                self._sc._fc_index.pop(id(self._idx), None)
                self._sc._own.pop(id(fc._rec), None)
                return
        raise RuntimeError(f"F-Curve '{fc.data_path}[{fc.array_index}]' not found in action '{self._owner.name}'")

    def clear(self):
        F = self._sc._doc["fcurves"]
        for i in self._idx:
            self._sc._own.pop(id(F[i]), None)
        del self._idx[:]
        self._sc._fc_index.pop(id(self._idx), None)


class Action(ID):
    """An action. `frame_range` is its manual range when `use_frame_range`, else its keys' first and last frames
    (handles left out; (0, 0) without keys), as Blender gives it."""

    __slots__ = ()
    HOOKED = False
    STRUCT = "Action"
    ID_TYPE = "ACTION"
    KIND = "actions"
    PROPS = None
    REFUSED = {"groups": "action groups are kept only as each F-curve's group name",
               "pose_markers": "not in the scene file"}

    @property
    def fcurves(self):
        return ActionFCurves(self._sc, self._rec["fcurves"], self)

    @property
    def frame_range(self):
        r = self._rec
        F = self._sc._doc["fcurves"]
        if r["use_frame_range"] or not any(id(F[i]) in self._sc._own for i in r["fcurves"]):
            return tuple(num_in(x) for x in r["frame_range"])
        return self._sc._key_range(r)

    @property
    def frame_start(self):
        return self.frame_range[0]

    @frame_start.setter
    def frame_start(self, v):
        self._manual(0, v)

    @property
    def frame_end(self):
        return self.frame_range[1]

    @frame_end.setter
    def frame_end(self, v):
        self._manual(1, v)

    def _manual(self, k, v):
        x = scalar("Action", "frame_start", self._schema()["frame_start"], v)
        r = self._rec
        fr = [num_in(a) for a in r["frame_range"]] if r["use_frame_range"] else list(self.frame_range)
        fr[k] = x
        r["frame_range"] = [num_out(a) for a in fr]


# --- animation data, NLA, drivers --------------------------------------------------------------------------------

class AnimData(Struct):
    __slots__ = ("_id",)
    HOOKED = False
    STRUCT = "AnimData"
    PROPS = None

    def __init__(self, sc, rec, idb):
        super().__init__(sc, rec)
        object.__setattr__(self, "_id", idb)

    @property
    def id_data(self):
        return self._id

    @property
    def action(self):
        n = self._rec["action"]
        return None if n is None else self._sc.actions[n]

    @action.setter
    def action(self, v):
        if v is None:
            self._rec["action"] = None
            return
        if not isinstance(v, Action):
            raise TypeError(f"bpy_struct: item.attr = val: AnimData.action expected a Action type, not "
                            f"{type(v).__name__}")
        root = "NODETREE" if self._rec["owner"]["embedded"] else OWNER_ROOT.get(self._rec["owner"]["collection"])
        if v._rec["id_root"] in ("", None):
            v._rec["id_root"] = root
        elif v._rec["id_root"] != root:
            return  # Blender reports it and leaves the action unassigned (no exception)
        self._rec["action"] = v.name

    @property
    def nla_tracks(self):
        return NlaTracks(self._sc, self._rec["nla_tracks"], NlaTrack, self)

    @property
    def drivers(self):
        return Drivers(self._sc, [d["fcurve"] for d in self._rec["drivers"]], self)


class NlaTracks(RecList):
    __slots__ = ()

    def new(self, prev=None):
        rec = table().record("nla_track")
        rec["name"] = unique_in([r["name"] for r in self._recs], rec["name"], rec["name"])
        if prev is None:
            self._recs.append(rec)
        else:
            self._recs.insert(self._index(prev, "NLA track") + 1, rec)
        return self._h(rec)

    def remove(self, track):
        del self._recs[self._index(track, "NLA track")]
        self._sc._forget(track._rec)

    @property
    def active(self):
        raise NotModelled("nla_tracks.active", "UI state")


class NlaTrack(Struct):
    __slots__ = ("_ad",)
    HOOKED = False
    STRUCT = "NlaTrack"
    PROPS = None

    def __init__(self, sc, rec, ad):
        super().__init__(sc, rec)
        object.__setattr__(self, "_ad", ad)

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        tracks = self._ad._rec["nla_tracks"]
        self._rec["name"] = unique_in([t["name"] for t in tracks if t is not self._rec], v, "NlaTrack")

    @property
    def strips(self):
        return NlaStrips(self._sc, self._rec["strips"], NlaStrip, self._ad)


def _all_strips(strips):
    for s in strips:
        yield s
        yield from _all_strips(s["strips"])


STRIP_FIELDS = frozenset({
    "name", "type", "frame_start", "frame_end", "action_frame_start", "action_frame_end", "scale", "repeat",
    "blend_type", "extrapolation", "blend_in", "blend_out", "use_auto_blend", "influence", "use_animated_influence",
    "strip_time", "use_animated_time", "use_animated_time_cyclic", "use_reverse", "mute", "use_sync_length"})
STRIP_FRAMES = {"frame_start", "frame_end", "action_frame_start", "action_frame_end", "scale", "repeat",
                "frame_start_ui", "frame_end_ui", "use_sync_length"}


class NlaStrips(RecList):
    __slots__ = ()

    def new(self, name, start, action):
        """A strip of `action` at `start`: named after the action (unique among the animation data's strips; the name
        asked for is not used, as Blender does), its length the action's range."""
        if not isinstance(action, Action):
            raise TypeError("NlaStrips.new(): action must be an Action")
        a0, a1 = action.frame_range
        s = float(int(start))
        e = s + (a1 - a0)
        for r in self._recs:
            if not (e <= num_in(r["frame_start"]) or s >= num_in(r["frame_end"])):
                raise RuntimeError("Error: Unable to add strip (the track does not have any space to accommodate "
                                   "this new strip)\n")
        ad = self._args[0]
        rec = table().record("strip")
        names = [x["name"] for t in ad._rec["nla_tracks"] for x in _all_strips(t["strips"])]
        vals = {"name": unique_in(names, action.name, "NlaStrip"), "frame_start": s, "frame_end": f32(e),
                "frame_start_ui": s, "frame_end_ui": f32(e), "frame_start_raw": s, "frame_end_raw": f32(e),
                "action_frame_start": a0, "action_frame_end": a1}
        for k, v in vals.items():
            if k in rec or k == "name":
                rec[k] = v
            if k in rec["props"]:
                rec["props"][k] = v
        rec["action"] = action.name
        i = 0
        while i < len(self._recs) and num_in(self._recs[i]["frame_start"]) < s:
            i += 1
        self._recs.insert(i, rec)
        return self._h(rec)

    def remove(self, strip):
        del self._recs[self._index(strip, "NLA strip")]
        self._sc._forget(strip._rec)


def _f(x):
    return np.float32(num_in(x))


class NlaStrip(Struct):
    """A strip. Its frames follow each other as Blender's setters make them (recorded: tests/data/
    native_model_nla.json), in 32-bit arithmetic: `action_frame_start` (at most the end), `action_frame_end` (at
    least the start), `scale` (0.0001 to 1000), `repeat` (0.01 to 1000) set the end to start + length x scale x repeat
    (an action length of 0 counts 1); `frame_start_ui` moves the strip (its length kept); `frame_end_ui` sets the end
    and the action end that gives it; `frame_start`, `frame_end` set only themselves; a blend is kept within the
    length less the other blend (after a change of length: in first, then out); `use_auto_blend = False` zeroes the
    blends. Another strip of the track is not moved (overlaps are not checked: not recorded). Setting
    `use_animated_time` / `use_animated_influence` True gives the strip its own curve `strip_time` / `influence` when
    it has none (appended to its curves; unsetting keeps it): `strip_time` without keys, `influence` with one key at
    the strip's start holding its influence (a new key's defaults, handles at (0, 0)); both extrapolated constant
    (recorded: tests/data/native_model_nla_curves.json)."""

    __slots__ = ("_ad",)
    STRUCT = "NlaStrip"
    TOP = STRIP_FIELDS
    CLAMP = {"scale": (0.0001, 1000.0), "repeat": (0.01, 1000.0)}

    def _set(self, name, v):
        r = self._rec
        if name in ("use_auto_blend",):
            if v:
                raise NotModelled("NlaStrip.use_auto_blend = True",
                                  "Blender then computes the blends from the strip's neighbours (not recorded)")
            self._put("use_auto_blend", False)
            self._put("blend_in", 0.0)
            self._put("blend_out", 0.0)
            return
        if name in ("use_animated_time", "use_animated_influence"):
            super()._set(name, v)
            if self._get(name):
                self._own_curve("strip_time" if name == "use_animated_time" else "influence")
            return
        if name not in STRIP_FRAMES and name not in ("blend_in", "blend_out"):
            return super()._set(name, v)
        p = self._schema()[name]
        if p["type"] == "BOOLEAN":
            return self._put(name, scalar("NlaStrip", name, p, v))
        x = np.float32(scalar("NlaStrip", name, dict(p, range=["-inf", "inf"]), v))
        s, e = _f(r["frame_start"]), _f(r["frame_end"])
        a0, a1 = _f(r["action_frame_start"]), _f(r["action_frame_end"])
        sc_, rep = _f(r["scale"]), _f(r["repeat"])
        if name in self.CLAMP:
            lo, hi = self.CLAMP[name]
            x = np.float32(min(max(x, np.float32(lo)), np.float32(hi)))
        if name == "action_frame_start":
            a0 = min(x, a1)
        elif name == "action_frame_end":
            a1 = max(x, a0)
        elif name == "scale":
            sc_ = x
        elif name == "repeat":
            rep = x
        elif name == "frame_start_ui":
            e = np.float32(x + (e - s))
            s = x
        elif name == "frame_end_ui":
            a1 = np.float32(a0 + np.float32(np.float32(x - s) / np.float32(sc_ * rep)))
            e = x
        elif name == "frame_start":
            s = x
        elif name == "frame_end":
            e = x
        elif name in ("blend_in", "blend_out"):
            other = _f(r["blend_out" if name == "blend_in" else "blend_in"])
            self._put(name, float(min(max(x, np.float32(0)), max(np.float32(e - s - other), np.float32(0)))))
            return
        if name in ("action_frame_start", "action_frame_end", "scale", "repeat"):
            length = a1 - a0 if a1 != a0 else np.float32(1)
            e = np.float32(s + np.float32(np.float32(length * sc_) * rep))
        for k, val in (("frame_start", s), ("frame_end", e), ("frame_start_ui", s), ("frame_end_ui", e),
                       ("frame_start_raw", s), ("frame_end_raw", e),
                       ("action_frame_start", a0), ("action_frame_end", a1), ("scale", sc_), ("repeat", rep)):
            self._put(k, float(val))
        n = np.float32(e - s)
        bi = min(max(_f(r["blend_in"]), np.float32(0)), max(np.float32(n - _f(r["blend_out"])), np.float32(0)))
        self._put("blend_in", float(bi))
        self._put("blend_out", float(min(max(_f(r["blend_out"]), np.float32(0)), max(np.float32(n - bi), np.float32(0)))))

    def _own_curve(self, path):
        """The strip's curve `path` made as Blender's flag makes it, unless it has one."""
        if self.fcurves.find(path) is not None:
            return
        sc, idx = self._sc, self._rec["fcurves"]
        rec = table().record("fcurve")
        rec["data_path"] = path
        idx.append(sc._new_fcurve(rec))
        sc._fc_index.pop(id(idx), None)
        sc._adopt(rec, self._rec)
        if path == "influence":
            kp = self.fcurves.find(path).keyframe_points
            kp.add(1)
            kp[0].co = (self.frame_start, self.influence)

    def _put(self, name, raw):
        """Stored where the record keeps it (its top level and `props`)."""
        r = self._rec
        if name in r:
            r[name] = raw
        if name in r.get("props", {}):
            r["props"][name] = raw

    def __init__(self, sc, rec, ad):
        super().__init__(sc, rec)
        object.__setattr__(self, "_ad", ad)

    def _get(self, name):
        if name in STRIP_FRAMES and name in self._rec:
            return num_in(self._rec[name]) if not isinstance(self._rec[name], bool) else self._rec[name]
        return super()._get(name)

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        names = [x["name"] for t in self._ad._rec["nla_tracks"] for x in _all_strips(t["strips"]) if x is not self._rec]
        n = unique_in(names, v, "NlaStrip")
        self._rec["name"] = n
        if "name" in self._rec["props"]:
            self._rec["props"]["name"] = n

    @property
    def action(self):
        n = self._rec["action"]
        return None if n is None else self._sc.actions[n]

    @action.setter
    def action(self, v):
        ref = self._sc._idref_of(v, "Action", "NlaStrip.action")
        self._rec["action"] = None if ref is None else ref["name"]

    @property
    def fcurves(self):
        return CurveList(self._sc, self._rec["fcurves"], self)

    @property
    def modifiers(self):
        return FModifiers(self._sc, self._rec["modifiers"], FModifier)

    @property
    def strips(self):
        return NlaStrips(self._sc, self._rec["strips"], NlaStrip, self._ad)


class Drivers(CurveList):
    """An ID's drivers (their F-curves)."""

    __slots__ = ()

    def remove(self, fc):
        self._sc._driver_remove_fc(self._owner, fc)

    def new(self, data_path, index=0):
        return self._sc._driver_add(self._owner._id, data_path, index)


class Driver(Struct):
    """A driver. Recorded (simple_expr): a driver whose type is not SCRIPTED reads False once it has a variable (its
    expression is not parsed then). A SCRIPTED driver whose expression or variables changed gets
    `is_simple_expression` by Blender's recorded rule (`simple_expression`, tests/data/native_model_simple_rule.*)
    when it is read or written; null (unknown) where the rule has no recorded case."""

    __slots__ = ()
    HOOKED = False
    STRUCT = "Driver"
    PROPS = None

    @property
    def variables(self):
        vs = Variables(self._sc, self._rec["variables"], Variable)
        vs._drv = self._rec
        return vs

    @property
    def is_simple_expression(self):
        return settle_simple(self._rec)

    def _store(self, name, raw):
        super()._store(name, raw)
        if name == "expression":
            self._rec["is_simple_expression"] = None
        if name in ("expression", "type"):
            unparsed(self._rec)


def unparsed(rec):
    """Blender's rule for a driver that is not SCRIPTED: with a variable its expression is not parsed (False)."""
    if rec["type"] != "SCRIPTED" and rec["variables"]:
        rec["is_simple_expression"] = False


def settle_simple(rec):
    """A SCRIPTED driver's `is_simple_expression` decided where unknown (null): `simple_expression` on its
    expression and its variables' names. Returns the value."""
    if rec.get("is_simple_expression") is None and rec["type"] == "SCRIPTED":
        rec["is_simple_expression"] = simple_expression(rec["expression"], {v["name"] for v in rec["variables"]})
    return rec.get("is_simple_expression")


# Blender's simple expression evaluator, as recorded (tests/data/native_model_simple_rule.py): the functions and
# their argument counts that it takes (None: any count of one or more)
SIMPLE_FUNCS = {"lerp": {3}, "pow": {2}, "min": None, "max": None, "clamp": {1, 3}, "smoothstep": {3},
                "log": {1, 2}, "atan2": {2}, "fmod": {2},
                **{f: {1} for f in ("abs", "sqrt", "exp", "sin", "cos", "tan", "asin", "acos", "atan", "floor",
                                    "ceil", "trunc", "round", "int", "degrees", "radians")}}
SIMPLE_NAMES = {"frame", "pi", "True", "False"}


def simple_expression(expr, names):
    """Whether Blender's simple evaluator takes `expr` with variables `names`: True, False, or None where no
    recorded case decides (an untested function arity, an operator not recorded). Recorded: decimal numbers
    (`1e3`, `.5`; not `0x10`, `1_000`), the variables, `frame`, `pi`, `True`/`False`; + - * /, unary - + not,
    comparisons (chained), and/or, `a if c else b`, the functions of SIMPLE_FUNCS; False for `**` `%` `//`,
    attributes, subscripts, strings, keyword arguments, unknown names or functions, a function with too few
    arguments."""
    import ast
    import io
    import re
    import tokenize
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(expr).readline))
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, tokenize.TokenError, IndentationError):
        return False
    for t in toks:
        if t.type == tokenize.STRING:
            return False
        if t.type == tokenize.NUMBER and not re.fullmatch(r"(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", t.string):
            return False
    ok = (ast.Add, ast.Sub, ast.Mult, ast.Div)
    cmp = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
    unknown = False
    stack = [tree.body]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Constant):
            if not isinstance(n.value, (int, float)):
                return False
        elif isinstance(n, ast.Name):
            if n.id not in names and n.id not in SIMPLE_NAMES:
                return False
        elif isinstance(n, ast.BinOp):
            if isinstance(n.op, (ast.Pow, ast.Mod, ast.FloorDiv)):
                return False
            if not isinstance(n.op, ok):
                unknown = True
            stack += [n.left, n.right]
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
                unknown = True
            stack.append(n.operand)
        elif isinstance(n, ast.Compare):
            if not all(isinstance(o, cmp) for o in n.ops):
                unknown = True
            stack += [n.left, *n.comparators]
        elif isinstance(n, ast.BoolOp):
            stack += n.values
        elif isinstance(n, ast.IfExp):
            stack += [n.test, n.body, n.orelse]
        elif isinstance(n, ast.Call):
            f = n.func.id if isinstance(n.func, ast.Name) else None
            if f not in SIMPLE_FUNCS or n.keywords or any(isinstance(a, ast.Starred) for a in n.args):
                return False
            want, k = SIMPLE_FUNCS[f], len(n.args)
            if k == 0 or (want is not None and k < min(want)):
                return False
            if want is not None and k not in want:
                unknown = True
            stack += n.args
        elif isinstance(n, (ast.Attribute, ast.Subscript)):
            return False
        else:
            unknown = True
    return None if unknown else True


class Variables(RecList):
    """A driver's variables: a new one is `var`, then `var_001`... (an underscore, as Blender names them)."""

    __slots__ = ("_drv",)

    def new(self):
        rec = table().record("driver_variable")
        names = {r["name"] for r in self._recs}
        n, i = rec["name"], 0
        while n in names:
            i += 1
            n = f"{rec['name']}_{i:03d}"
        rec["name"] = n
        self._recs.append(rec)
        self._names_changed()
        return self._h(rec)

    def remove(self, v):
        del self._recs[self._index(v, "driver variable")]
        self._sc._forget(v._rec)
        self._names_changed()

    def _names_changed(self):
        """The variables' names are what the simple evaluator's parse sees: decided again when next read/written."""
        if self._drv["type"] == "SCRIPTED":
            self._drv["is_simple_expression"] = None
        unparsed(self._drv)


TARGETS = {"SINGLE_PROP": 1, "TRANSFORMS": 1, "CONTEXT_PROP": 1, "ROTATION_DIFF": 2, "LOC_DIFF": 2}


class Variable(Struct):
    __slots__ = ()
    HOOKED = False
    STRUCT = "DriverVariable"
    PROPS = None

    @property
    def targets(self):
        return RecList(self._sc, self._rec["targets"], Target)

    def _store(self, name, raw):
        super()._store(name, raw)
        if name == "type":
            ts = self._rec["targets"]
            n = TARGETS[raw]
            while len(ts) < n:
                ts.append(table().record("driver_variable")["targets"][0])
            del ts[n:]


ID_CLASS = {}  # id_type -> handle class (filled by model.py)


class Target(Struct):
    """A driver variable's target. Its `id` must be of its `id_type`; its `value` (the resolved single property the
    dump keeps) is re-resolved from the model on `Scene.write` once the target changes."""

    __slots__ = ()
    HOOKED = False
    STRUCT = "DriverTarget"
    PROPS = None

    @property
    def id_type(self):
        """Not in the scene file's records (the dump skips `id_type` everywhere): the type of its `id`, else the one
        written, else Blender's default (OBJECT)."""
        r = self._rec
        return r.get("id_type") or (r["id"]["id_type"] if r.get("id") else "OBJECT")

    @id_type.setter
    def id_type(self, v):
        self._rec["id_type"] = scalar("DriverTarget", "id_type", self._schema()["id_type"], v)
        if self._rec.get("id") and self._rec["id"]["id_type"] != v:
            self._store("id", None)

    @property
    def id(self):
        r = self._rec.get("id")
        return None if r is None else self._sc._idref(r)

    @id.setter
    def id(self, v):
        t = self.id_type
        cls = ID_CLASS.get(t)
        if v is not None and (cls is None or not isinstance(v, cls)):
            want = cls.STRUCT if cls is not None else t.title()
            raise TypeError(f"bpy_struct: item.attr = val: DriverTarget.id expected a {want} type, not "
                            f"{type(v).__name__}")
        self._store("id", None if v is None else {"id_type": v.ID_TYPE, "name": v.name})
        if v is not None:
            self._rec.pop("id_type", None)  # the id holds its type; the dump has no `id_type` field

    def _store(self, name, raw):
        super()._store(name, raw)
        self._rec["value"] = None
        self._sc._stale_targets.add(id(self._rec))


mutating(KeyPoints, "add", "clear", "remove", "foreach_set", subject=lambda self, *a, **k: self._fc._rec, keys=True)
mutating(FCurve, "update", keys=True)
mutating(FModifiers, "new", "remove")
mutating(ActionFCurves, "new", "remove", "clear", subject=lambda self, *a, **k: self._owner._rec, keys=True)
mutating(NlaTracks, "new", "remove")
mutating(NlaStrips, "new", "remove")
mutating(Variables, "new", "remove")
