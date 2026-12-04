"""mathutils' `Vector`, `Matrix`, `Quaternion`, `Euler`, `bvhtree.BVHTree` and `kdtree.KDTree` outside Blender: the
names, argument forms and results of Blender 4.2's, over numpy float64 arrays (`mkmmd.scn.xf` picks this or Blender's).

Every rule here was found from Blender's numbers (tests/blender_scn_xf_cases.py records them, tests/test_scn_xf.py
replays them): results agree with Blender's within 1e-6 of the value's scale; Blender keeps 32-bit floats, these 64.
Where Blender's 32-bit rounding picks a branch (a gimbal pole, a singular matrix, a quaternion's sign) the threshold or
the rule is stated beside the code. A value wraps a numpy array `_a`: a matrix's rows, columns and translation are views
of its array (a write through them writes the matrix, as Blender's owned values do); `wrap(array)` makes a value over
storage the caller keeps (the native scene's handles)."""
import math
import operator

import numpy as np

from mkmmd.scn import _xf32

__all__ = ["Vector", "Matrix", "Quaternion", "Euler"]

_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
_AXES = {"X": 0, "Y": 1, "Z": 2}
_GIMBAL = 3.75e-5      # cos(middle angle) at or below this: a gimbal pole, the last angle 0 (bisected in Blender)
_TINY2 = 1e-35         # a vector of squared length at or below this normalises to zero (Blender's numbers)
_NO = object()                                       # "no fallback given"
_FLT_MAX = float(np.finfo(np.float32).max)


def _scalar(o):
    """`o` as a float if mathutils takes it as a number, else None."""
    if isinstance(o, (float, int)) and not isinstance(o, bool):
        return float(o)
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return None


def _seq(o, what):
    """A float64 array from a sequence (a value of this module, a numpy array, any iterable of numbers)."""
    if isinstance(o, _Base):
        return o._a.copy()
    try:
        if isinstance(o, np.ndarray):
            a = o.astype(np.float64)
        elif isinstance(o, (list, tuple)):
            a = np.array(o, np.float64)
        else:
            a = np.array(list(o), np.float64)
    except (TypeError, ValueError) as e:
        raise TypeError(f"{what}: expected a sequence of numbers") from e
    if a.ndim != 1:
        raise ValueError(f"{what}: expected a flat sequence of numbers")
    return a


def _vec_n(o, n, what):
    a = _seq(o, what)
    if a.size != n:
        raise ValueError(f"{what}: sequence size is {a.size}, expected {n}")
    return a


def _f32(x):
    """A Python number as the 32-bit float mathutils takes it as (a float64 of its value)."""
    return float(np.float32(x))


def _r32(a):
    """Blender keeps 32-bit floats: a value's array rounded to them (kept as float64, exact)."""
    return a.astype(np.float32).astype(np.float64)


def _step1(s, name):
    """A slice of step 1 (mathutils refuses others)."""
    if s.step not in (None, 1):
        raise IndexError(f"{name}[begin:end]: only step 1 slices are supported")
    return s


def _normalize_in(a):
    """Vector.normalize on the array `a`: a 4D vector's xyz only (its w kept, Blender's numbers); mathutils' 32-bit
    bits (`_xf32.normalized`; squared length at or below 1e-35: zero)."""
    v = a[:3]
    v[:] = _xf32.normalized(v)


class _Base:
    """What the four value types share: an array `_a`, frozen and owned states, the sequence protocol."""
    __slots__ = ("_a", "_frozen", "_owner", "_wrapped")
    _name = "Base"

    @classmethod
    def _n(cls, a, owner=None):
        o = object.__new__(cls)
        o._a, o._frozen, o._owner, o._wrapped = (a if owner is not None else _r32(a)), False, owner, False
        return o

    @classmethod
    def wrap(cls, a):
        """A value over the caller's own float64 array (no copy): writes go to it, as Blender's wrapped values do."""
        if not isinstance(a, np.ndarray) or a.dtype != np.float64:
            raise TypeError(f"{cls.__name__}.wrap: expected a float64 numpy array")
        o = cls._n(a, owner=a)                        # no rounding copy: the caller's storage itself
        o._owner = None
        o._wrapped = True
        return o

    def _w(self):
        if self._frozen:
            raise TypeError(f"{self._name} is frozen (immutable)")

    @property
    def is_frozen(self):
        return self._frozen

    @property
    def is_wrapped(self):
        return self._wrapped

    @property
    def is_valid(self):
        return True

    @property
    def owner(self):
        return self._owner

    def freeze(self):
        if self._owner is not None or self._wrapped:
            raise TypeError(f"{self._name}.freeze(): cannot freeze wrapped/owned data")
        self._frozen = True
        return self

    def copy(self):
        return type(self)._n(self._a.copy())

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self.copy()

    def __len__(self):
        return len(self._a)

    def __iter__(self):
        return iter(self._a.tolist())

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self._a[_step1(i, self._name)].tolist())
        i = operator.index(i)
        n = len(self._a)
        if not -n <= i < n:
            raise IndexError(f"{self._name}[index]: out of range")
        return float(self._a[i])

    def __setitem__(self, i, v):
        self._w()
        if isinstance(i, slice):
            i = _step1(i, self._name)
            vals = _seq(v, f"{self._name}[slice] = value")
            if len(range(*i.indices(len(self._a)))) != vals.size:
                raise ValueError(f"{self._name}[begin:end] = []: size mismatch in slice assignment")
            self._a[i] = vals
            return
        i = operator.index(i)
        n = len(self._a)
        if not -n <= i < n:
            raise IndexError(f"{self._name}[index] = x: assignment index out of range")
        f = _scalar(v)
        if f is None:
            raise TypeError(f"{self._name}[index] = x: assigned value not a number")
        self._a[i] = f

    def __array__(self, dtype=None, copy=None):
        return np.array(self._a, dtype=dtype)

    def __hash__(self):
        if not self._frozen:
            raise TypeError(f"{self._name} is not frozen (mutable), call freeze first")
        return hash((self._name, tuple(self._a.tolist())))

    def __eq__(self, o):
        if type(o) is not type(self) or self._a.shape != o._a.shape:
            return False
        return bool(np.array_equal(self._a, o._a))

    def __ne__(self, o):
        return not self.__eq__(o)


def _component(i, ch, name):
    """The property of component `i` (`ch`), refused where the value is too short (a 3D Vector's w)."""
    def get(self):
        if len(self._a) <= i:
            raise AttributeError(f"{name}.{ch}: unavailable on {len(self._a)}d vector")
        return float(self._a[i])

    def put(self, v):
        if len(self._a) <= i:
            raise AttributeError(f"{name}.{ch} = x: unavailable on {len(self._a)}d vector")
        self._w()
        f = _scalar(v)
        if f is None:
            raise TypeError(f"{name}.{ch} = x: assigned value not a number")
        self._a[i] = f
    return property(get, put)


def _fmt(x):
    return repr(float(x))


# Vector ---------------------------------------------------------------------------------------------------------------

class Vector(_Base):
    __slots__ = ()
    _name = "Vector"

    def __init__(self, seq=None):
        a = np.zeros(3) if seq is None else _seq(seq, "mathutils.Vector()")
        if a.size < 2:
            raise ValueError(f"mathutils.Vector(): sequence size is {a.size}, expected >= 2")
        self._a, self._frozen, self._owner, self._wrapped = _r32(a), False, None, False

    # class methods
    @classmethod
    def Fill(cls, size, fill=0.0):
        if size < 2:
            raise ValueError("Vector.Fill(): invalid size")
        return cls._n(np.full(int(size), float(fill)))

    @classmethod
    def Range(cls, start, stop=None, step=1):
        if stop is None:
            start, stop = 0, start
        a = np.arange(start, stop, step, dtype=np.float64)
        if a.size < 2:
            raise ValueError("Vector.Range(): invalid size")
        return cls._n(a)

    @classmethod
    def Linspace(cls, start, stop, size):
        if size < 2:
            raise ValueError("Vector.Linspace(): invalid size")
        return cls._n(np.linspace(float(start), float(stop), int(size)))

    @classmethod
    def Repeat(cls, vector, size):
        a = _seq(vector, "Vector.Repeat()")
        if size < 2:
            raise ValueError("Vector.Repeat(): invalid size")
        return cls._n(np.resize(a, int(size)))

    def __repr__(self):
        return f"Vector(({', '.join(_fmt(x) for x in self._a)}))"

    def __str__(self):
        return f"<Vector ({', '.join(f'{x:.4f}' for x in self._a)})>"

    x, y, z, w = (_component(i, ch, "Vector") for i, ch in enumerate("xyzw"))

    @property
    def length(self):
        return float(_xf32.length(self._a)) if len(self._a) == 3 else float(math.sqrt(self._a @ self._a))

    @length.setter
    def length(self, v):
        self._w()
        v = float(v)
        if v < 0.0:
            raise ValueError("Vector.length = value: cannot set a vectors length to a negative value")
        n = math.sqrt(self._a @ self._a)
        if n != 0.0:
            self._a[:] = _r32(self._a * (v / n))      # a 32-bit result (the value's form itself: not recorded)

    magnitude = length

    @property
    def length_squared(self):
        return float(self._a @ self._a)

    # in place
    def normalize(self):
        self._w()
        _normalize_in(self._a)

    def negate(self):
        self._w()
        np.negative(self._a, out=self._a)

    def zero(self):
        self._w()
        self._a[:] = 0.0

    def _resize(self, n):
        if self._owner is not None or self._wrapped:
            raise TypeError("Vector.resize(): cannot resize a vector that has an owner")
        self._w()
        a = np.zeros(n)
        k = min(n, len(self._a))
        a[:k] = self._a[:k]
        if n == 4 and len(self._a) < 4:
            a[3] = 1.0
        self._a = a

    def resize(self, size):
        if not 2 <= size:
            raise ValueError("Vector.resize(): invalid size")
        self._resize(int(size))

    def resize_2d(self):
        self._resize(2)

    def resize_3d(self):
        self._resize(3)

    def resize_4d(self):
        self._resize(4)

    def rotate(self, other):
        self._w()
        if len(self._a) == 2:
            m = _rot_matrix(other, 2)
        elif len(self._a) == 3:
            m = _rot_matrix(other, 3)
        else:
            raise ValueError("Vector.rotate(): must be a 2D or 3D vector")
        self._a[:] = m @ self._a

    # copies
    def normalized(self):
        v = Vector._n(self._a.copy())
        _normalize_in(v._a)
        return v

    def copy(self):
        return Vector._n(self._a.copy())

    __copy__ = copy

    def resized(self, size):
        if size < 2:
            raise ValueError("Vector.resized(): invalid size")
        a = np.zeros(int(size))
        k = min(int(size), len(self._a))
        a[:k] = self._a[:k]
        return Vector._n(a)

    def to_2d(self):
        return Vector._n(self._a[:2].copy())

    def to_3d(self):
        a = np.zeros(3)
        k = min(3, len(self._a))
        a[:k] = self._a[:k]
        return Vector._n(a)

    def to_4d(self):
        a = np.array([0.0, 0.0, 0.0, 1.0])
        k = min(4, len(self._a))
        a[:k] = self._a[:k]
        return Vector._n(a)

    def to_tuple(self, precision=-1):
        if precision == -1:
            return tuple(self._a.tolist())
        return tuple(round(x, precision) for x in self._a.tolist())

    def dot(self, other):
        o = _vec_n(other, len(self._a), "Vector.dot(other), invalid 'other' arg")
        return float(_xf32.dot(self._a, o))

    def cross(self, other):
        n = len(self._a)
        o = _vec_n(other, n, "Vector.cross(other), invalid 'other' arg")
        if n == 3:
            return Vector._n(_xf32.cross(self._a, o).astype(np.float64))
        if n == 2:
            return float(self._a[0] * o[1] - self._a[1] * o[0])
        raise ValueError("Vector must be 2D or 3D")

    def angle(self, other, fallback=_NO):
        o = _vec_n(other, len(self._a), "Vector.angle(other), invalid 'other' arg")
        a = self._a[:3]                                  # a 4D vector's angle is its xyz's (Blender's numbers)
        o = o[:3]
        la, lb = a @ a, o @ o
        if la == 0.0 or lb == 0.0:
            if fallback is not _NO:
                return fallback
            raise ValueError("Vector.angle(other): zero length vectors have no valid angle")
        if len(a) == 3:                                  # mathutils' 32-bit bits (`_xf32.angle`)
            return float(_xf32.angle(a, o))
        return _angle_unit(a / math.sqrt(la), o / math.sqrt(lb))

    def angle_signed(self, other, fallback=_NO):
        if len(self._a) != 2:
            raise ValueError("Vector.angle_signed(other): must be 2D")
        o = _vec_n(other, 2, "Vector.angle_signed(other), invalid 'other' arg")
        if not (self._a @ self._a) or not (o @ o):
            if fallback is not _NO:
                return fallback
            raise ValueError("Vector.angle_signed(other): zero length vectors have no valid angle")
        a, b = self._a, o
        return float(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b) * -1.0)

    def lerp(self, other, factor):
        o = _vec_n(other, len(self._a), "Vector.lerp(other), invalid 'other' arg")
        t = float(factor)
        return Vector._n(_xf32.lerp(self._a, o, t).astype(np.float64))     # mathutils' 32-bit bits

    def slerp(self, other, factor, fallback=_NO):
        if len(self._a) > 3:
            raise ValueError("Vector.slerp(): only 2D and 3D vectors are supported")
        o = _vec_n(other, len(self._a), "Vector.slerp(other), invalid 'other' arg")
        t = float(factor)
        la, lb = math.sqrt(self._a @ self._a), math.sqrt(o @ o)
        if la == 0.0 or lb == 0.0:
            if fallback is not _NO:
                return fallback
            raise ValueError("Vector.slerp(): zero length vectors unsupported")
        a, b = self._a / la, o / lb
        c = float(a @ b)
        if c < -1.0 + 1e-6:                          # opposite: no plane to turn in
            if fallback is not _NO:
                return fallback
            raise ValueError("Vector.slerp(): opposite vectors unsupported")
        c = min(1.0, c)
        th = math.acos(c)
        if th < 1e-12:
            return Vector._n(a * (1.0 - t) + b * t)
        s = math.sin(th)
        return Vector._n(a * (math.sin((1.0 - t) * th) / s) + b * (math.sin(t * th) / s))

    def project(self, other):
        o = _vec_n(other, len(self._a), "Vector.project(other), invalid 'other' arg")
        d = o @ o
        return Vector._n(o * ((self._a @ o) / d) if d else np.zeros_like(o))

    def reflect(self, mirror):
        n = _seq(mirror, "Vector.reflect(mirror)")
        if n.size != len(self._a):
            raise ValueError("Vector.reflect(mirror): vectors must have the same dimensions")
        k = min(3, n.size)
        m = n[:k]
        ln = math.sqrt(m @ m)
        if ln:
            m = m / ln
        r = self._a[:k] - m * (2.0 * (self._a[:k] @ m))
        if n.size == 4:                                  # Blender's numbers: a 4D result's w is the mirror's x
            r = np.append(r, n[0])
        return Vector._n(r)

    def orthogonal(self):
        if len(self._a) == 2:
            return Vector._n(np.array([self._a[1], -self._a[0]]))
        if len(self._a) != 3:
            raise ValueError("Vector.orthogonal(): Vector must be 3D or 2D")
        return Vector._n(_ortho(self._a))

    def rotation_difference(self, other):
        if len(self._a) != 3:
            raise ValueError("Vector.rotation_difference(): expects both vectors to be size 3")
        o = _vec_n(other, 3, "Vector.rotation_difference(other), invalid 'other' arg")
        return Quaternion._n(_xf32.rotation_difference(self._a, o).astype(np.float64))   # mathutils' 32-bit bits

    def to_track_quat(self, track="Z", up="Y"):
        if len(self._a) != 3:
            raise ValueError("Vector.to_track_quat(): only for 3D vectors")
        return Quaternion._n(_track_quat(self._a, track, up))

    # operators
    def _other(self, o, what, op):
        if isinstance(o, Vector):
            if len(o._a) != len(self._a):
                raise AttributeError(f"Vector {what}: vectors must have the same dimensions for this operation")
            return o._a
        raise AttributeError(f"Vector {what}: (Vector {op} {type(o).__name__}) invalid type for this operation")

    def __add__(self, o):
        return Vector._n(self._a + self._other(o, "addition", "+"))

    def __sub__(self, o):
        return Vector._n(self._a - self._other(o, "subtraction", "-"))

    def __radd__(self, o):
        raise AttributeError(f"Vector addition: ({type(o).__name__} + Vector) invalid type for this operation")

    def __rsub__(self, o):
        raise AttributeError(f"Vector subtraction: ({type(o).__name__} - Vector) invalid type for this operation")

    def __iadd__(self, o):
        b = self._other(o, "addition", "+=")
        self._w()
        self._a[:] = _r32(self._a + b)                   # 32-bit result also on wrapped/owned storage
        return self

    def __isub__(self, o):
        b = self._other(o, "subtraction", "-=")
        self._w()
        self._a[:] = _r32(self._a - b)
        return self

    def __mul__(self, o):
        if isinstance(o, Vector):
            if len(o._a) != len(self._a):
                raise ValueError("Vector multiplication: vectors must have the same dimensions for this operation")
            return Vector._n(self._a * o._a)
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between 'Vector' and "
                            f"'{type(o).__name__}' types")
        return Vector._n(self._a * _f32(f))

    def __rmul__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between '{type(o).__name__}' and "
                            f"'Vector' types")
        return Vector._n(self._a * _f32(f))

    def __imul__(self, o):
        if isinstance(o, Vector):
            if len(o._a) != len(self._a):
                raise ValueError("Vector multiplication: vectors must have the same dimensions for this operation")
            self._w()
            self._a[:] = _r32(self._a * o._a)
            return self
        f = _scalar(o)
        if f is None:
            raise TypeError(f"In place element-wise multiplication: not supported between 'Vector' and "
                            f"'{type(o).__name__}' types")
        self._w()
        self._a[:] = _r32(self._a * _f32(f))
        return self

    def __truediv__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError("Vector division: Vector must be divided by a float")
        if f == 0.0:
            raise ZeroDivisionError("Vector division: divide by zero error")
        return Vector._n(self._a * _f32(1.0 / _f32(f)))

    def __itruediv__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError("Vector division: Vector must be divided by a float")
        if f == 0.0:
            raise ZeroDivisionError("Vector division: divide by zero error")
        self._w()
        self._a[:] = _r32(self._a * _f32(1.0 / _f32(f)))
        return self

    def __matmul__(self, o):
        if isinstance(o, Vector):
            if len(o._a) != len(self._a):
                raise ValueError("Vector multiplication: vectors must have the same dimensions for this operation")
            return float(_xf32.dot(self._a, o._a))
        if isinstance(o, Matrix):
            m = o._a
            n = len(self._a)
            if m.shape[0] == n:
                return Vector._n(self._a @ m)
            if m.shape == (4, 4) and n == 3:
                return Vector._n((np.append(self._a, 1.0) @ m)[:3])
            raise ValueError("vector * matrix: matrix column size and the vector size must be the same")
        return NotImplemented

    def __neg__(self):
        return Vector._n(-self._a)

    def __pos__(self):
        return Vector._n(self._a.copy())

    def _cmp(self, o, op):
        if not isinstance(o, Vector):
            return NotImplemented
        if len(o._a) != len(self._a):
            raise TypeError("Vector comparison: vectors must have the same dimensions")
        return op(self._a @ self._a, o._a @ o._a)

    def __lt__(self, o):
        return self._cmp(o, operator.lt)

    def __le__(self, o):
        return self._cmp(o, operator.le)

    def __gt__(self, o):
        return self._cmp(o, operator.gt)

    def __ge__(self, o):
        return self._cmp(o, operator.ge)

    __eq__ = _Base.__eq__
    __hash__ = _Base.__hash__


def _swizzle(name):
    idx = ["xyzw".index(c) for c in name]
    hi = max(idx)

    def get(self):
        if hi >= len(self._a):
            raise AttributeError(f"Vector.{name}: unavailable on {len(self._a)}d vector")
        return Vector._n(self._a[idx])

    if len(set(idx)) < len(idx):
        def put(self, v):
            raise AttributeError(f"Vector.{name}: swizzle with repeated components cannot be set")
    else:
        def put(self, v):
            if hi >= len(self._a):
                raise AttributeError(f"Vector.{name} = x: unavailable on {len(self._a)}d vector")
            self._w()
            self._a[idx] = _vec_n(v, len(idx), f"Vector.{name} = x")
    return property(get, put)


def _make_swizzles():
    import itertools
    for n in (2, 3, 4):
        for combo in itertools.product("xyzw", repeat=n):
            setattr(Vector, "".join(combo), _swizzle("".join(combo)))


_make_swizzles()


# Matrix ---------------------------------------------------------------------------------------------------------------

class _Access:
    """`Matrix.col` / `Matrix.row`: indexing gives the column or row as a Vector over the matrix's own storage."""
    __slots__ = ("_m", "_col")

    def __init__(self, m, col):
        self._m, self._col = m, col

    def __len__(self):
        return self._m._a.shape[1 if self._col else 0]

    def _view(self, i):
        if self._m._frozen:                       # Blender's numbers: a frozen matrix gives no row or column views
            raise TypeError("Matrix is frozen (immutable)")
        return Vector._n(self._m._a[:, i] if self._col else self._m._a[i], self._m)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self._view(k) for k in range(len(self))[i])
        i = operator.index(i)
        n = len(self)
        if not -n <= i < n:
            raise IndexError("matrix[attribute]: array index out of range")
        return self._view(i % n)

    def __setitem__(self, i, v):
        self._m._w()
        n = self._m._a.shape[0 if self._col else 1]
        if isinstance(i, slice):
            for k, row in zip(range(len(self))[i], v, strict=True):
                self[k] = row
            return
        i = operator.index(i)
        a = _vec_n(v, n, "matrix[i] = value")
        if self._col:
            self._m._a[:, i] = a
        else:
            self._m._a[i] = a

    def __iter__(self):
        return (self._view(i) for i in range(len(self)))


def _rows(rows):
    if isinstance(rows, Matrix):
        return rows._a.copy()
    if isinstance(rows, np.ndarray):
        a = rows.astype(np.float64)
    else:
        try:
            rs = [np.asarray(r._a if isinstance(r, _Base) else (r if isinstance(r, (list, tuple, np.ndarray))
                                                                else list(r)), np.float64) for r in rows]
        except TypeError as e:
            raise TypeError("Matrix(): expects no args or a single arg containing 2-4 numeric sequences") from e
        if not rs or any(r.ndim != 1 for r in rs) or len({r.size for r in rs}) != 1:
            raise TypeError("Matrix(): expects no args or a single arg containing 2-4 numeric sequences")
        a = np.array(rs)
    if a.ndim != 2 or not (2 <= a.shape[0] <= 4 and 2 <= a.shape[1] <= 4):
        raise TypeError("Matrix(): expects no args or a single arg containing 2-4 numeric sequences")
    return a


class Matrix(_Base):
    __slots__ = ()
    _name = "Matrix"

    def __init__(self, rows=None):
        a = np.eye(4) if rows is None else _rows(rows)
        self._a, self._frozen, self._owner, self._wrapped = _r32(a), False, None, False

    def __repr__(self):
        rows = [f"({', '.join(_fmt(x) for x in r)})" for r in self._a]
        return "Matrix((" + ",\n        ".join(rows) + "))"

    def __str__(self):
        r, c = self._a.shape
        head = f"<Matrix {r}x{c} "
        rows = [f"({', '.join(f'{x:.4f}' for x in row)})" for row in self._a]
        return head + ("\n" + " " * len(head)).join(rows) + ">"

    # class methods
    @classmethod
    def Identity(cls, size):
        if not 2 <= size <= 4:
            raise ValueError("Matrix.Identity(): matrix size must be between 2 and 4")
        return cls._n(np.eye(int(size)))

    @classmethod
    def Translation(cls, vector):
        a = _seq(vector, "Matrix.Translation(vector)")
        if not 3 <= a.size <= 4:
            raise ValueError("Matrix.Translation(vector): expected a 3 or 4 sized vector")
        m = np.eye(4)
        m[:a.size, 3] = a                             # a 4D vector's w goes to the corner (Blender's numbers)
        return cls._n(m)

    @classmethod
    def Diagonal(cls, vector):
        a = _seq(vector, "Matrix.Diagonal(vector)")
        if not 2 <= a.size <= 4:
            raise ValueError("Matrix.Diagonal(vector): expected a 2-4 sized vector")
        return cls._n(np.diag(a))

    @classmethod
    def Rotation(cls, angle, size, axis=None):
        angle = float(angle)
        size = int(size)
        if size not in (2, 3, 4):
            raise ValueError("Matrix.Rotation(): can only return a 2x2 3x3 or 4x4 matrix")
        c, s = math.cos(angle), math.sin(angle)
        if size == 2:
            if axis is not None and not (isinstance(axis, str) and axis in _AXES):   # a letter is ignored
                raise ValueError("Matrix.Rotation(): cannot create a 2x2 rotation matrix around arbitrary axis")
            return cls._n(np.array([[c, -s], [s, c]]))
        if axis is None:
            raise ValueError("Matrix.Rotation(): axis of rotation for 3d and 4d matrices is required")
        if isinstance(axis, str):
            if axis not in _AXES:
                raise ValueError("Matrix.Rotation(): the axis argument must be a single 'X', 'Y', 'Z' character")
            m3 = _xf32.axis_mat3(_AXES[axis], angle).astype(np.float64)               # mathutils' 32-bit bits
        else:
            n = _vec_n(axis, 3, "Matrix.Rotation(angle, size, axis)")
            m3 = _xf32.axis_angle_mat3(n, angle).astype(np.float64) if n.any() else np.eye(3)   # no axis: no turn
        return cls._n(m3 if size == 3 else _to4(m3))

    @classmethod
    def Scale(cls, factor, size, axis=None):
        f = float(factor)
        size = int(size)
        if size not in (2, 3, 4):
            raise ValueError("Matrix.Scale(): can only return a 2x2 3x3 or 4x4 matrix")
        k = min(size, 3)
        if axis is None:
            m = np.eye(k) * f
        else:
            n = _vec_n(axis, k, "Matrix.Scale(factor, size, axis)")
            ln = math.sqrt(n @ n)
            n = n / ln if ln else n
            m = np.eye(k) + (f - 1.0) * np.outer(n, n)
        return cls._n(_to4(m) if size == 4 else m)

    @classmethod
    def Shear(cls, plane, size, factor):
        size = int(size)
        if size == 2:
            f = float(factor)
            m = np.eye(2)
            if plane == "X":
                m[0, 1] = f
            elif plane == "Y":
                m[1, 0] = f
            else:
                raise ValueError("Matrix.Shear(): expected: X, Y or wrong matrix size for shearing plane")
            return cls._n(m)
        if size not in (3, 4):
            raise ValueError("Matrix.Shear(): can only return a 2x2 3x3 or 4x4 matrix")
        f0, f1 = _vec_n(factor, 2, "Matrix.Shear()")
        m = np.eye(3)
        if plane == "XY":
            m[0, 2], m[1, 2] = f0, f1
        elif plane == "XZ":
            m[0, 1], m[2, 1] = f0, f1
        elif plane == "YZ":
            m[1, 0], m[2, 0] = f0, f1
        else:
            raise ValueError("Matrix.Shear(): expected: X, Y, XY, XZ, YZ")
        return cls._n(_to4(m) if size == 4 else m)

    @classmethod
    def OrthoProjection(cls, axis, size):
        size = int(size)
        if size not in (2, 3, 4):
            raise ValueError("Matrix.OrthoProjection(): can only return a 2x2 3x3 or 4x4 matrix")
        k = min(size, 3)
        if isinstance(axis, str):
            keep = {"X": "X", "Y": "Y", "XY": "XY", "XZ": "XZ", "YZ": "YZ"}.get(axis)
            if keep is None or (k == 2 and len(keep) > 1) or (k == 3 and len(keep) < 2):
                raise ValueError("Matrix.OrthoProjection(): unknown plane")
            m = np.diag([1.0 if "XYZ"[i] in keep else 0.0 for i in range(k)])
        else:
            n = _vec_n(axis, k, "Matrix.OrthoProjection(axis, size)")
            ln = n @ n
            n = n / math.sqrt(ln) if ln else n
            m = np.eye(k) - np.outer(n, n)
        return cls._n(_to4(m) if size == 4 else m)

    @classmethod
    def LocRotScale(cls, location, rotation, scale):
        m = np.eye(4)
        r = np.eye(3)
        if rotation is not None:                      # a Matrix as it is, not normalised (Blender's numbers)
            r = rotation._m3().copy() if isinstance(rotation, Matrix) else \
                _quat_to_m3(rotation._a) if isinstance(rotation, Quaternion) else _rot_matrix(rotation, 3)
        if scale is not None:
            r = r * _vec_n(scale, 3, "Matrix.LocRotScale(scale)")
        m[:3, :3] = r
        if location is not None:
            m[:3, 3] = _vec_n(location, 3, "Matrix.LocRotScale(location)")
        return cls._n(m)

    # access
    @property
    def col(self):
        return _Access(self, True)

    @property
    def row(self):
        return _Access(self, False)

    def __len__(self):
        return self._a.shape[0]

    def __iter__(self):
        return iter(self.row)

    def __getitem__(self, i):
        return self.row[i]

    def __setitem__(self, i, v):
        self.row[i] = v

    def _need4(self, what):
        if self._a.shape != (4, 4):
            raise AttributeError(f"Matrix.{what}: inappropriate matrix size, must be 4x4")

    @property
    def translation(self):
        self._need4("translation")
        v = Vector._n(self._a[:3, 3], self)
        v._frozen = self._frozen
        return v

    @translation.setter
    def translation(self, v):
        self._need4("translation")
        self._w()
        self._a[:3, 3] = _vec_n(v, 3, "Matrix.translation")

    def _square(self, what):
        if self._a.shape[0] != self._a.shape[1]:
            raise ValueError(f"Matrix.{what}: only square matrices are supported")

    def _need34(self, what):
        if self._a.shape not in ((3, 3), (4, 4)):
            raise AttributeError(f"Matrix.{what}: inappropriate matrix size - expects 3x3 or 4x4 matrix")

    @property
    def median_scale(self):
        """The length of the 3x3 part times (1, 1, 1) / sqrt(3) (Blender's numbers)."""
        self._need34("median_scale")
        v = self._a[:3, :3] @ np.full(3, 1.0 / math.sqrt(3.0))
        return float(math.sqrt(v @ v))

    @property
    def is_negative(self):
        self._need34("is_negative")
        return bool(_det3(self._a[:3, :3]) < 0.0)

    @property
    def is_orthogonal(self):
        self._need34("is_orthogonal")
        g = self._a.T @ self._a
        return bool(np.all(np.abs(g - np.eye(len(g))) < 1.5e-5))

    @property
    def is_orthogonal_axis_vectors(self):
        self._need34("is_orthogonal_axis_vectors")
        g = self._a.T @ self._a
        return bool(np.all(np.abs(g - np.diag(np.diag(g))) < 1.5e-5))

    @property
    def is_identity(self):
        self._square("is_identity")
        return bool(np.array_equal(self._a, np.eye(len(self._a))))

    def _m3(self):
        r, c = self._a.shape
        if r < 3 or c < 3:
            raise ValueError("Matrix: inappropriate matrix size - expects 3x3 or 4x4 matrix")
        return self._a[:3, :3]

    def determinant(self):
        self._square("determinant")
        return float(_det(self._a))

    # in place
    def identity(self):
        self._square("identity")
        self._w()
        self._a[:] = np.eye(len(self._a))

    def zero(self):
        self._w()
        self._a[:] = 0.0
        return None

    def transpose(self):
        self._square("transpose(d)")
        self._w()
        self._a[:] = self._a.T.copy()

    def invert(self, fallback=_NO):
        self._square("invert(ed)")
        self._w()
        inv = _inverse(self._a)
        if inv is None:
            if fallback is _NO:
                raise ValueError("Matrix.invert(ed): matrix does not have an inverse")
            if not isinstance(fallback, Matrix) or fallback._a.shape != self._a.shape:
                raise TypeError("Matrix.invert: matrix argument has wrong size")
            inv = fallback._a.copy()
        self._a[:] = inv

    def invert_safe(self):
        self._square("invert_safe")
        self._w()
        self._a[:] = _inverse_safe(self._a)

    def normalize(self):
        self._w()
        self._a[:] = _normalized_m(self._a)

    def adjugate(self):
        self._square("adjugate(d)")
        self._w()
        self._a[:] = _adjugate(self._a)

    def resize_4x4(self):
        if self._owner is not None or self._wrapped:
            raise TypeError("Matrix.resize_4x4(): cannot resize wrapped data - make a copy and resize that")
        self._w()
        self._a = _pad(self._a, 4)

    def rotate(self, other):
        self._w()
        m = self._m3()
        self._a[:3, :3] = _rot_matrix(other, 3) @ m

    # copies
    def copy(self):
        return Matrix._n(self._a.copy())

    __copy__ = copy

    def inverted(self, fallback=_NO):
        self._square("invert(ed)")
        inv = _inverse(self._a)
        if inv is None:
            if fallback is _NO:
                raise ValueError("Matrix.invert(ed): matrix does not have an inverse")
            return fallback
        return Matrix._n(inv)

    def inverted_safe(self):
        self._square("invert_safe")
        return Matrix._n(_inverse_safe(self._a))

    def transposed(self):
        self._square("transpose(d)")
        return Matrix._n(self._a.T.copy())

    def adjugated(self):
        self._square("adjugate(d)")
        return Matrix._n(_adjugate(self._a))

    def normalized(self):
        return Matrix._n(_normalized_m(self._a))

    def to_2x2(self):
        return Matrix._n(_pad(self._a, 2))

    def to_3x3(self):
        return Matrix._n(_pad(self._a, 3))

    def to_4x4(self):
        return Matrix._n(_pad(self._a, 4))

    def to_translation(self):
        self._need4("to_translation()")
        return Vector._n(self._a[:3, 3].copy())

    def to_scale(self):
        m = self._m3()
        s = _len32(m)                                 # column lengths in 32 bits (Port7: Blender's 0.99999994)
        return Vector._n(-s if _det3(m) < 0.0 else s)

    # (helper beside the class: see `_len32` below)

    def to_quaternion(self):
        return Quaternion._n(_m3_to_quat(self._m3()))

    def to_euler(self, order="XYZ", euler_compat=None):
        if order not in _ORDERS:
            raise ValueError(f"Matrix.to_euler(): order '{order}' not found")
        if euler_compat is not None and not isinstance(euler_compat, Euler):
            raise TypeError(f"to_euler() argument 2 must be Euler, not {type(euler_compat).__name__}")
        m = _normalized_cols(self._m3())
        e = _m3_to_euler(m, order, None if euler_compat is None else euler_compat._a)
        return Euler._n(e, order=order)

    def decompose(self):
        if self._a.shape != (4, 4):
            raise ValueError("Matrix.decompose(): inappropriate matrix size - expects 4x4 matrix")
        loc, rot, sc = _xf32.decompose(self._a)                         # mathutils' 32-bit bits
        return Vector._n(loc.astype(np.float64)), Quaternion._n(rot.astype(np.float64)), Vector._n(sc.astype(np.float64))

    def lerp(self, other, factor):
        raise NotImplementedError("Matrix.lerp: not used by the stages and not matched to Blender's")

    # operators
    def __matmul__(self, o):
        if isinstance(o, Matrix):
            if self._a.shape[1] != o._a.shape[0]:
                raise ValueError("matrix1 * matrix2: matrix1 number of columns and the matrix2 number of rows "
                                 "must be the same")
            return Matrix._n(_xf32.matmul(self._a, o._a).astype(np.float64))
        if isinstance(o, Vector):
            n = len(o._a)
            r, c = self._a.shape
            if c == n or ((r, c) == (4, 4) and n == 3):      # mathutils' 32-bit bits (`_xf32.matvec`)
                return Vector._n(_xf32.matvec(self._a, o._a).astype(np.float64))
            raise ValueError("matrix * vector: len(matrix.col) and len(vector) must be the same, except for 4x4 "
                             "matrix * 3D vector.")
        raise TypeError(f"Matrix multiplication: not supported between 'Matrix' and '{type(o).__name__}' types")

    def __imatmul__(self, o):
        if not isinstance(o, Matrix):
            raise TypeError(f"In place matrix multiplication: not supported between 'Matrix' and "
                            f"'{type(o).__name__}' types")
        if self._a.shape[1] != o._a.shape[0] or o._a.shape[0] != o._a.shape[1]:
            raise ValueError("matrix1 * matrix2: matrix1 number of columns and the matrix2 number of rows "
                             "must be the same")
        self._w()
        self._a[:] = self._a @ o._a
        return self

    def __mul__(self, o):
        if isinstance(o, Matrix):
            if o._a.shape != self._a.shape:
                raise ValueError("matrix1 * matrix2: matrices must have the same dimensions for this operation")
            return Matrix._n(self._a * o._a)
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between 'Matrix' and "
                            f"'{type(o).__name__}' types")
        return Matrix._n(self._a * f)

    def __rmul__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between '{type(o).__name__}' and "
                            f"'Matrix' types")
        return Matrix._n(self._a * f)

    def __imul__(self, o):
        r = self * o
        self._w()
        self._a[:] = r._a
        return self

    def _same(self, o, what):
        if not isinstance(o, Matrix):
            raise TypeError(f"Matrix {what}: ({type(self).__name__} and {type(o).__name__}) invalid type for this "
                            f"operation")
        if o._a.shape != self._a.shape:
            raise ValueError(f"Matrix {what}: matrices must have the same dimensions for this operation")
        return o._a

    def __add__(self, o):
        return Matrix._n(self._a + self._same(o, "addition"))

    def __sub__(self, o):
        return Matrix._n(self._a - self._same(o, "subtraction"))

    __eq__ = _Base.__eq__
    __hash__ = _Base.__hash__


# Quaternion -----------------------------------------------------------------------------------------------------------

class Quaternion(_Base):
    __slots__ = ()
    _name = "Quaternion"

    def __init__(self, seq=None, angle=_NO):
        if seq is None:
            a = np.array([1.0, 0.0, 0.0, 0.0])
        elif angle is not _NO:
            ax = _vec_n(seq, 3, "Quaternion(axis, angle)")
            if ax.any():                                    # mathutils' 32-bit bits (`_xf32.axis_angle_quat`)
                a = _xf32.axis_angle_quat(ax, angle).astype(np.float64)
            else:
                a = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            v = _seq(seq, "mathutils.Quaternion()")
            if v.size == 4:
                a = v
            elif v.size == 3:                          # a rotation vector (the exponential map)
                a = _expmap_quat(v)
            else:
                raise ValueError(f"mathutils.Quaternion(): sequence size is {v.size}, expected 4 or 3")
        self._a, self._frozen, self._owner, self._wrapped = _r32(a), False, None, False

    def __repr__(self):
        return f"Quaternion(({', '.join(_fmt(x) for x in self._a)}))"

    def __str__(self):
        w, x, y, z = self._a
        return f"<Quaternion (w={w:.4f}, x={x:.4f}, y={y:.4f}, z={z:.4f})>"

    w, x, y, z = (_component(i, ch, "Quaternion") for i, ch in enumerate("wxyz"))

    @property
    def magnitude(self):
        return float(math.sqrt(self._a @ self._a))

    @property
    def angle(self):
        return float(_xf32.quat_angle(self._a))                   # mathutils' 32-bit bits

    @angle.setter
    def angle(self, v):
        self._w()
        ln = math.sqrt(self._a @ self._a)
        q = _qnormalized(self._a)
        axis, _ = _quat_axis_angle(q)
        self._a[:] = _axis_angle_quat(axis, _wrap_angle(float(v))) * ln

    @property
    def axis(self):
        axis, _ = _quat_axis_angle(_qnormalized(self._a))
        return Vector._n(axis)

    @axis.setter
    def axis(self, v):
        self._w()
        ln = math.sqrt(self._a @ self._a)
        _, ang = _quat_axis_angle(_qnormalized(self._a))
        ax = _vec_n(v, 3, "Quaternion.axis = value")
        self._a[:] = _axis_angle_quat(ax if ax @ ax else np.array([1.0, 0.0, 0.0]), ang) * ln

    # in place
    def normalize(self):
        self._w()
        self._a[:] = _qnormalized(self._a)

    def invert(self):
        self._w()
        self._a[:] = _qinverse(self._a)

    def conjugate(self):
        self._w()
        self._a[1:] *= -1.0

    def negate(self):
        self._w()
        np.negative(self._a, out=self._a)

    def identity(self):
        self._w()
        self._a[:] = (1.0, 0.0, 0.0, 0.0)

    def rotate(self, other):
        self._w()
        ln = math.sqrt(self._a @ self._a)
        m = _rot_matrix(other, 3) @ _quat_to_m3(_qnormalized(self._a))
        self._a[:] = _m3_to_quat(m) * ln

    def make_compatible(self, other):
        self._w()
        o = _quat_arg(other, "Quaternion.make_compatible(other)")
        if _qdot_unit(self._a, o) < 0.0:
            np.negative(self._a, out=self._a)

    # copies
    def copy(self):
        return Quaternion._n(self._a.copy())

    __copy__ = copy

    def normalized(self):
        return Quaternion._n(_qnormalized(self._a))

    def inverted(self):
        return Quaternion._n(_qinverse(self._a))

    def conjugated(self):
        return Quaternion._n(self._a * np.array([1.0, -1.0, -1.0, -1.0]))

    def dot(self, other):
        return float(self._a @ _quat_arg(other, "Quaternion.dot(other)"))

    def cross(self, other):
        return Quaternion._n(_qmul(self._a, _quat_arg(other, "Quaternion.cross(other)")))

    def to_matrix(self):
        return Matrix._n(_quat_to_m3(self._a))

    def to_euler(self, order="XYZ", euler_compat=None):
        if order not in _ORDERS:
            raise ValueError(f"Quaternion.to_euler(): order '{order}' not found")
        if euler_compat is not None and not isinstance(euler_compat, Euler):
            raise TypeError(f"to_euler() argument 2 must be Euler, not {type(euler_compat).__name__}")
        m = _quat_to_m3(_qnormalized(self._a))
        return Euler._n(_m3_to_euler(m, order, None if euler_compat is None else euler_compat._a), order=order)

    def to_axis_angle(self):
        axis, ang = _quat_axis_angle(_qnormalized(self._a))
        return Vector._n(axis), float(ang)

    def to_exponential_map(self):
        axis, ang = _quat_axis_angle(_qnormalized(self._a))
        return Vector._n(axis * ang)

    def to_swing_twist(self, axis):
        if axis not in _AXES:
            raise ValueError("Quaternion.to_swing_twist(): the axis argument must be a single 'X', 'Y', 'Z' character")
        sw, tw = _swing_twist(self._a, _AXES[axis])
        return Quaternion._n(sw), float(tw)

    def rotation_difference(self, other):
        """self⁻¹ @ other, neither normalised (Blender's numbers)."""
        o = _quat_arg(other, "Quaternion.rotation_difference(other)")
        return Quaternion._n(_xf32.quat_mul(_qinverse(self._a), o).astype(np.float64))   # mathutils' bits

    def slerp(self, other, factor):
        o = _quat_arg(other, "Quaternion.slerp(other)")
        t = float(factor)
        if not 0.0 <= t <= 1.0:
            raise ValueError("Quaternion.slerp(): interpolation factor must be between 0.0 and 1.0")
        return Quaternion._n(_xf32.quat_slerp(self._a, o, t).astype(np.float64))     # mathutils' 32-bit bits

    # operators
    def __matmul__(self, o):
        if isinstance(o, Quaternion):
            return Quaternion._n(_xf32.quat_mul(self._a, o._a).astype(np.float64))
        if isinstance(o, Vector):
            if len(o._a) != 3:
                raise ValueError("Vector multiplication: only 3D vector rotations (with quats) currently supported")
            return Vector._n(_qrot(self._a, o._a))
        raise TypeError(f"Quaternion multiplication: not supported between 'Quaternion' and "
                        f"'{type(o).__name__}' types")

    def __imatmul__(self, o):
        if not isinstance(o, Quaternion):
            raise TypeError(f"In place quaternion multiplication: not supported between 'Quaternion' and "
                            f"'{type(o).__name__}' types")
        self._w()
        self._a[:] = _xf32.quat_mul(self._a, o._a)
        return self

    def __mul__(self, o):
        if isinstance(o, Quaternion):
            return Quaternion._n(self._a * o._a)
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between 'Quaternion' and "
                            f"'{type(o).__name__}' types")
        return Quaternion._n(self._a * f)

    def __rmul__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError(f"Element-wise multiplication: not supported between '{type(o).__name__}' and "
                            f"'Quaternion' types")
        return Quaternion._n(self._a * f)

    def __truediv__(self, o):
        f = _scalar(o)
        if f is None:
            raise TypeError("Quaternion division: Quaternion must be divided by a float")
        if f == 0.0:
            raise ZeroDivisionError("Quaternion division: divide by zero error")
        return Quaternion._n(self._a * (1.0 / f))

    def __add__(self, o):
        if not isinstance(o, Quaternion):
            raise TypeError(f"Quaternion addition: ({type(self).__name__} + {type(o).__name__}) invalid type for "
                            f"this operation")
        return Quaternion._n(self._a + o._a)

    def __sub__(self, o):
        if not isinstance(o, Quaternion):
            raise TypeError(f"Quaternion subtraction: ({type(self).__name__} - {type(o).__name__}) invalid type "
                            f"for this operation")
        return Quaternion._n(self._a - o._a)

    def __neg__(self):
        return Quaternion._n(-self._a)

    def __pos__(self):
        return self.copy()

    __eq__ = _Base.__eq__
    __hash__ = _Base.__hash__


# Euler ----------------------------------------------------------------------------------------------------------------

class Euler(_Base):
    __slots__ = ("_order",)
    _name = "Euler"

    def __init__(self, angles=None, order="XYZ"):
        a = np.zeros(3) if angles is None else _seq(angles, "mathutils.Euler()")
        if a.size != 3:
            raise ValueError(f"mathutils.Euler(): sequence size is {a.size}, expected 3")
        if order not in _ORDERS:
            raise ValueError(f"Euler(): order '{order}' not found")
        self._a, self._frozen, self._owner, self._wrapped, self._order = _r32(a), False, None, False, order

    @classmethod
    def _n(cls, a, owner=None, order="XYZ"):
        o = object.__new__(cls)
        o._a, o._frozen, o._owner, o._wrapped, o._order = (a if owner is not None else _r32(a)), False, owner, False, order
        return o

    @classmethod
    def wrap(cls, a, order="XYZ"):
        o = super().wrap(a)
        o._order = order
        return o

    def __repr__(self):
        return f"Euler(({', '.join(_fmt(x) for x in self._a)}), '{self._order}')"

    def __str__(self):
        x, y, z = self._a
        return f"<Euler (x={x:.4f}, y={y:.4f}, z={z:.4f}), order='{self._order}'>"

    x, y, z = (_component(i, ch, "Euler") for i, ch in enumerate("xyz"))

    @property
    def order(self):
        return self._order

    @order.setter
    def order(self, v):
        self._w()
        if v not in _ORDERS:
            raise ValueError(f"Euler.order = value: order '{v}' not found")
        self._order = v

    def copy(self):
        return Euler._n(self._a.copy(), order=self._order)

    __copy__ = copy

    def zero(self):
        self._w()
        self._a[:] = 0.0

    def to_matrix(self):
        return Matrix._n(_euler_to_m3(self._a, self._order))

    def to_quaternion(self):
        return Quaternion._n(_euler_to_quat(self._a, self._order))

    def make_compatible(self, other):
        self._w()
        o = _vec_n(other, 3, "Euler.make_compatible(other)")
        self._a[:] = _euler_compat(self._a, o)

    def rotate_axis(self, axis, angle):
        self._w()
        if axis not in _AXES:
            raise ValueError("Euler.rotate_axis(): expected axis to be 'X', 'Y' or 'Z'")
        m = _euler_to_m3(self._a, self._order) @ _axis_rot(_AXES[axis], float(angle))
        self._a[:] = _m3_to_euler(m, self._order)        # no compat: the plain solution (Blender's numbers)

    def rotate(self, other):
        self._w()
        m = _rot_matrix(other, 3) @ _euler_to_m3(self._a, self._order)
        self._a[:] = _m3_to_euler(_normalized_cols(m), self._order, self._a.copy())

    def __eq__(self, o):
        return _Base.__eq__(self, o) and self._order == o._order

    __hash__ = _Base.__hash__


# the maths ------------------------------------------------------------------------------------------------------------

def _to4(m3):
    m = np.eye(4)
    m[:3, :3] = m3
    return m


def _pad(a, n):
    """`a` cut or grown to n x n, the new diagonal 1 (Matrix.to_NxN)."""
    m = np.eye(n)
    r, c = min(n, a.shape[0]), min(n, a.shape[1])
    m[:r, :c] = a[:r, :c]
    return m


def _col_len(m):
    return np.sqrt(np.einsum("ij,ij->j", m, m))


def _normalized_cols(m):
    """Each column to unit length (Matrix.normalized()): mathutils' 32-bit bits (`_xf32.unit_columns`)."""
    return _xf32.unit_columns(m).astype(np.float64)


def _wrap_angle(a):
    """An angle into [-pi, pi) (a quaternion from an axis and an angle keeps w >= 0, Blender's numbers)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _normalized_m(a):
    """Matrix.normalized(): each of the first three columns of a 3x3 or 4x4 to unit length over its first three rows."""
    r, c = a.shape
    if (r, c) not in ((3, 3), (4, 4)):
        raise SystemError("Matrix.normalize(): can only use a 3x3 or 4x4 matrix")      # Blender's own error type
    return _xf32.unit_columns(a).astype(np.float64)       # a 4x4's 4th row scaled too (Blender's numbers)


def _det3(m):
    return (m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
            - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
            + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))


def _det(a):
    n = len(a)
    if n == 2:
        return a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    if n == 3:
        return _det3(a)
    return float(sum((-1) ** j * a[0, j] * _det3(np.delete(a[1:], j, axis=1)) for j in range(4)))


def _adjugate(a):
    """Matrix.adjugated(): the adjugate; a 3x3's as Blender gives it, its entries written over the matrix in place
    one after another, so the later ones read the earlier results (column-major order; Blender's numbers)."""
    n = len(a)
    if n == 2:
        return np.array([[a[1, 1], -a[0, 1]], [-a[1, 0], a[0, 0]]])
    if n == 3:
        m = a.T.copy()                                # m[col][row]
        m[0, 0] = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
        m[0, 1] = -m[0, 1] * m[2, 2] + m[0, 2] * m[2, 1]
        m[0, 2] = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]
        m[1, 0] = -m[1, 0] * m[2, 2] + m[1, 2] * m[2, 0]
        m[1, 1] = m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]
        m[1, 2] = -m[0, 0] * m[1, 2] + m[0, 2] * m[1, 0]
        m[2, 0] = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
        m[2, 1] = -m[0, 0] * m[2, 1] + m[0, 1] * m[2, 0]
        m[2, 2] = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
        return m.T.copy()
    adj = np.empty_like(a)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(a, i, axis=0), j, axis=1)
            adj[j, i] = (-1) ** (i + j) * _det(minor)
    return adj


def _inv32(a):
    """(inverse as float64 of its 32-bit values, singular): mathutils' bits for 3x3 and 4x4 (`_xf32.inverted`)."""
    if len(a) == 2:
        d = _det(a.astype(np.float32))
        return (None if d == 0.0 else np.linalg.inv(a)), d == 0.0
    inv, singular = _xf32.inverted(a)
    return inv.astype(np.float64), bool(singular)


def _singular(a):
    """Blender finds no inverse where the determinant, in its 32-bit floats, is 0 (underflow included)."""
    return _inv32(a)[1]


def _inverse(a):
    """The inverse (mathutils' 32-bit bits for 3x3 and 4x4), or None where Blender finds none."""
    inv, singular = _inv32(a)
    return None if singular else inv


def _inverse_safe(a):
    """Matrix.inverted_safe() (Blender's numbers): a singular matrix has 1e-8 added to its diagonal in 32-bit floats
    (an entry of 1 stays 1, the all-zero matrix inverts to 1e8); still singular, the identity."""
    inv, singular = _inv32(a)
    if not singular:
        return inv
    b = (a.astype(np.float32) + np.eye(len(a), dtype=np.float32) * np.float32(1e-8)).astype(np.float32)
    inv, singular = _inv32(b.astype(np.float64))
    return np.eye(len(a)) if singular else inv


def _axis_rot(i, angle):
    c, s = math.cos(angle), math.sin(angle)
    j, k = (i + 1) % 3, (i + 2) % 3
    m = np.eye(3)
    m[j, j], m[j, k], m[k, j], m[k, k] = c, -s, s, c
    return m


def _axis_angle_m3(n, angle):
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = n
    t = 1.0 - c
    return np.array([[c + t * x * x, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, c + t * y * y, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, c + t * z * z]])


def _rot_matrix(other, n):
    """A rotation as an n x n matrix from an Euler, a Quaternion or a Matrix (Vector.rotate and the like)."""
    if isinstance(other, Euler):
        m = _euler_to_m3(other._a, other._order)
    elif isinstance(other, Quaternion):
        m = _quat_to_m3(_qnormalized(other._a))
    elif isinstance(other, Matrix):
        m = other._a
        if n == 2:
            if m.shape != (2, 2):
                raise ValueError("Vector.rotate(): 2D vectors need a 2x2 matrix")
            return m
        if m.shape[0] < 3 or m.shape[1] < 3:
            raise ValueError("rotation: expected a 3x3 or 4x4 matrix")
        m = _normalized_cols(m[:3, :3])
    else:
        raise TypeError(f"rotation: expected a Euler, Quaternion or Matrix, not {type(other).__name__}")
    if n == 2:
        raise ValueError("Vector.rotate(): 2D vectors need a 2x2 matrix")
    return m


def _angle_unit(a, b):
    """The angle between unit vectors, exact near 0 and pi."""
    if a @ b >= 0.0:
        return float(2.0 * math.asin(min(1.0, np.linalg.norm(a - b) / 2.0)))
    return float(math.pi - 2.0 * math.asin(min(1.0, np.linalg.norm(a + b) / 2.0)))


def _safe_acos(x):
    return math.acos(max(-1.0, min(1.0, x)))


def _ortho(v):
    """Vector.orthogonal() for 3D, not normalised (Blender's numbers): from the largest component (a tie goes to the
    later axis) the other two summed and negated in its place, it copied into the other two places."""
    ax = np.abs(v)
    x, y, z = v
    if ax[2] >= ax[0] and ax[2] >= ax[1]:
        return np.array([z, z, -(x + y)])
    if ax[1] >= ax[0]:
        return np.array([y, -(x + z), y])
    return np.array([-(y + z), x, x])


def _axis_angle_quat(axis, angle):
    ln = math.sqrt(axis @ axis)
    if ln == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    h = 0.5 * angle
    return np.concatenate(([math.cos(h)], axis * (math.sin(h) / ln)))


def _expmap_quat(v):
    ang = math.sqrt(v @ v)
    if ang == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return _axis_angle_quat(v / ang, ang)


def _quat_axis_angle(q):
    """(axis, angle) of a unit quaternion, mathutils' 32-bit bits (3,000 + 3,000 recorded, 100 %): h = acosf(w),
    angle 2h, axis xyz / sinf(h) (32-bit quotients); where |sinf(h)| < 0.0005 (bracketed 4.9e-4 .. 6.0e-4) the
    vector part as it is, and (0, 1, 0) where that is zero."""
    q = np.asarray(q, np.float32)
    h = _xf32.acosf(np.clip(q[0], np.float32(-1), np.float32(1)))
    s = _xf32.sinf(h)
    axis = (q[1:] / s if abs(s) >= np.float32(0.0005) else q[1:]).astype(np.float64)
    if not axis.any():
        axis = np.array([0.0, 1.0, 0.0])
    return axis, float(h * np.float32(2))


def _qnormalized(q):
    """Quaternion.normalized(): mathutils' 32-bit bits (`_xf32.quat_normalized`; zero gives (0, 1, 0, 0))."""
    return _xf32.quat_normalized(q).astype(np.float64)


def _qinverse(q):
    """Quaternion.inverted(): mathutils' 32-bit bits (`_xf32.quat_inverted`; zero stays zero)."""
    return _xf32.quat_inverted(q).astype(np.float64)


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _qrot(q, v):
    """Quaternion @ Vector: mathutils' 32-bit bits (`_xf32.quat_vec`; a quaternion of length L scales v by L^2)."""
    return _xf32.quat_vec(q, v).astype(np.float64)


def _qdot_unit(a, b):
    return a @ b


def _quat_arg(o, what):
    if isinstance(o, Quaternion):
        return o._a
    return _vec_n(o, 4, what)


def _quat_to_m3(q):
    """The rotation matrix of q without normalising it (Blender's numbers: (1, 2, 3, 4) gives -49 in the corner):
    mathutils' 32-bit bits (`_xf32.quat_to_mat3`, 64 bits from sqrt(2) q, rounded once)."""
    return _xf32.quat_to_mat3(q).astype(np.float64)


def _m3_to_quat(m):
    """Matrix.to_quaternion: mathutils' 32-bit bits (`_xf32.mat3_to_quat`, its docstring has the form)."""
    return _xf32.mat3_to_quat(m).astype(np.float64)


def _order_axes(order):
    i, j, k = (_AXES[c] for c in order)
    par = 1.0 if (j - i) % 3 == 1 else -1.0           # +1 for XYZ, YZX, ZXY
    return i, j, k, par


def _euler_to_m3(e, order):
    m = np.eye(3)
    for ch, ang in zip(order, (e[_AXES[c]] for c in order)):
        m = _axis_rot(_AXES[ch], ang) @ m
    return m


def _euler_to_quat(e, order):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for ch in order:
        i = _AXES[ch]
        h = 0.5 * e[i]
        r = np.zeros(4)
        r[0], r[1 + i] = math.cos(h), math.sin(h)
        q = _qmul(r, q)
    return q


def _m3_to_euler(m, order, compat=None):
    """Euler angles of a matrix whose columns are unit already: mathutils' 32-bit bits (`_xf32.mat3_to_euler`)."""
    return _xf32.mat3_to_euler(m, order, compat, unit=False).astype(np.float64)


def _euler_compat(e, old):
    """Euler.make_compatible: mathutils' 32-bit bits (`_xf32.euler_compat`)."""
    return _xf32.euler_compat(e, old).astype(np.float64)


def _swing_twist(q, ax):
    """(swing, twist angle) about axis `ax`: the twist from q's direction, the swing q (not normalised) times the
    twist's inverse (Blender's numbers)."""
    t = math.atan2(q[1 + ax], q[0]) * 2.0
    tw = np.zeros(4)
    tw[0], tw[1 + ax] = math.cos(t / 2), math.sin(t / 2)
    sw = _qmul(q, tw * np.array([1.0, -1.0, -1.0, -1.0]))
    if t > math.pi:
        t -= 2 * math.pi
    elif t < -math.pi:
        t += 2 * math.pi
    return sw, t


_TRACK = {"X": (0, 1.0), "Y": (1, 1.0), "Z": (2, 1.0), "-X": (0, -1.0), "-Y": (1, -1.0), "-Z": (2, -1.0)}
_ARC_HALF = (2, 2, 0)       # the axis of the half turn when the direction is exactly opposite the track axis
# The twist (degrees) where the direction is exactly +-Z, so nothing fixes it: (track, up, direction's z > 0).
_TWIST_POLE = {("X", "Y"): (90, 90), ("X", "Z"): (0, 0), ("Y", "X"): (-90, -90), ("Y", "Z"): (0, 0),
               ("Z", "X"): (-180, -90), ("Z", "Y"): (180, 180), ("-X", "Y"): (90, 90), ("-X", "Z"): (0, 0),
               ("-Y", "X"): (-90, -90), ("-Y", "Z"): (0, 0), ("-Z", "X"): (-90, 180), ("-Z", "Y"): (180, 0)}
# The way round of an exact half-turn twist (the direction in a plane with world Z and the track axis, the up axis
# left pointing straight down): +1 or -1 (degrees 180 or -180), "z" for the sign of v's z (Blender's numbers).
_TWIST_HALF = {("X", "Z"): "z", ("-X", "Z"): "z", ("Y", "Z"): 1, ("-Y", "Z"): 1, ("Z", "X"): -1, ("Z", "Y"): 1,
               ("-Z", "X"): -1, ("-Z", "Y"): -1}


def _track_quat(v, track, up):
    """Vector.to_track_quat (Blender's numbers): the shortest turn taking the track axis onto the direction (v, or -v
    for a negative track), then a twist about the track axis turning the up axis as near world Z as it goes; an up
    axis that is the (negative) track's own gets no twist. Exactly opposite, the turn is the half turn about
    `_ARC_HALF`; exactly along +-Z the twist is `_TWIST_POLE`'s."""
    if track not in _TRACK:
        raise ValueError("Vector.to_track_quat(): invalid track axis, valid are: 'X', 'Y', 'Z', '-X', '-Y', '-Z'")
    if up not in _AXES:
        raise ValueError("Vector.to_track_quat(): invalid up axis, valid are: 'X', 'Y', 'Z'")
    ti, ts = _TRACK[track]
    ui = _AXES[up]
    if ti == ui and ts > 0:
        raise ValueError("Can't have the up axis match the track axis")
    ln = math.sqrt(v @ v)
    if ln == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = _xf32.track_quat_s(v.astype(np.float32).tolist(), track, up, exact_only=True)   # mathutils' 32-bit bits
    if q is not None:
        return np.array(q)
    # an exact half-turn twist or |v| < 1e-4: Blender's numbers as found in 64 bits (values, not bits)
    d = v * (ts / ln)
    t_axis = np.zeros(3)
    t_axis[ti] = 1.0
    c = np.cross(t_axis, d)
    lc = math.sqrt(c @ c)
    if lc > 1e-12:
        q1 = _axis_angle_quat(c / lc, _angle_unit(t_axis, d))
    elif d[ti] > 0.0:
        q1 = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        # opposite: the half turn about Y for X with no twist to follow, else `_ARC_HALF` (Blender's numbers)
        q1 = _axis_angle_quat(np.eye(3)[1 if (ti == ui and ti == 0) else _ARC_HALF[ti]], math.pi)
    if ti == ui:
        return q1
    if d[0] == 0.0 and d[1] == 0.0:
        psi = math.radians(_TWIST_POLE[(track, up)][0 if v[2] > 0.0 else 1])
    else:
        zl = _quat_to_m3(q1)[2]                       # world Z in the turned frame (the matrix's last row)
        u_axis = np.zeros(3)
        u_axis[ui] = 1.0
        num, den = zl @ np.cross(t_axis, u_axis), zl[ui]
        psi = math.atan2(num, den)
        if num == 0.0 and den < 0.0 and (track, up) in _TWIST_HALF:
            way = _TWIST_HALF[(track, up)]
            psi = math.pi if (way == 1 or (way == "z" and v[2] > 0.0)) else -math.pi
    q2 = np.zeros(4)
    q2[0], q2[1 + ti] = math.cos(0.5 * psi), math.sin(0.5 * psi)
    return _qmul(q1, q2)


def _len32(m):
    """A 3x3's column lengths as Matrix.to_scale forms them: ((a0 a0 + a1 a1) + a2 a2) and its root, all in 32 bits."""
    c = m.astype(np.float32)
    s = (c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]
    return np.sqrt(s).astype(np.float64)
