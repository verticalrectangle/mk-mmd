"""Core ops: ping (environment), list (names in the scene), q (evaluate an expression over frames); and mk's expression
namespace (`mk q`, check arguments, mk look --target, transitions' anchors), on the scene interface (mkmmd.scn): the
same code answers in Blender (`scn_bpy`: the ops as they always were) and natively on a built scene file
(`scn_native`: `mk q` and `mk check` after a native build, in this process, no Blender).

An expression over frames (`Space`) is evaluated ONCE for all its frames where its form allows it: the names give
COLUMNS (a value a frame, from one `sc.sample` of everything the expression names, found in its text before it runs)
and the arithmetic on them is mathutils' 32-bit arithmetic to the bit (`mkmmd.scn._xf32`, recorded from Blender:
tests/data/native_checks_vecops.json): a bone's head, tail, center, length, matrix; an object's loc, matrix,
visible; morph values; `screen()`; `frame` and `t`; vectors added, subtracted, negated, scaled and divided by numbers,
`@` and `dot`, `cross`, `length`, components (`.x`, `[i]`); a matrix `@` a vector or a matrix, its translation and
rows; numbers' arithmetic and comparisons; `dist`; lists and tuples of these. Any other form (`angle`, `normalized`,
`dir`, `quat`, `euler`, `to_*`, `math.*`, `np.*`, `min`/`max`, conditionals, a camera's name) is evaluated FRAME BY
FRAME over the same sampled rows (xf values: mathutils' own in Blender), with no call to the scene; and an expression
that reads the scene itself (`scene`, `bpy`, `arm(...)`, a bone's `local_quat`, an object's `dims` or `bbox`) puts the
scene on each frame before it is evaluated there, as `mk q` always did; natively `dims` and `bbox` read the object's
evaluated bounds on all the frames at once instead (mkmmd.native.checks.bounds_over)."""
import ast
import math
import sys

import numpy as np

from .. import scn
from ..core import shotstyle as SS
from ..scn import _xf32 as X32
from ..scn import xf
from . import scene as S
from .runtime import CTX, op

F32 = np.float32


def _blender(sc):
    """Is `sc` Blender's backend (its handles Blender's own, the scene's frame Blender's)."""
    return type(sc).__module__ == "mkmmd.blender.scn_bpy"


@op("ping")
def ping(args):
    import bpy
    sc = bpy.context.scene
    return {"blender": bpy.app.version_string, "python": sys.version.split()[0], "numpy": np.__version__,
            "mmd_tools": CTX["mmd_tools"], "file": bpy.data.filepath or None,
            "frame_range": [sc.frame_start, sc.frame_end], "fps": sc.render.fps / sc.render.fps_base,
            "resolution": [sc.render.resolution_x, sc.render.resolution_y]}


@op("list")
def list_names(args, sc=None):
    sc = sc or scn.current()
    kind = args.get("kind", "objects")
    scene = sc.scene
    if kind == "armatures":
        return [{"name": a.name, "root": a.parent.name if a.parent else None, "bones": len(a.pose.bones),
                 "mmd": S.is_mmd(a)} for a in S.armatures()]
    if kind == "bones":
        arm = S.find_armature(args.get("armature"))
        sem = {v: k for k, v in S.semantic_map(arm).items()}
        return [{"name": pb.name, "jp": S.name_j(pb), "semantic": sem.get(pb.name),
                 "parent": pb.parent.name if pb.parent else None} for pb in arm.pose.bones]
    if kind == "semantic":
        arm = S.find_armature(args.get("armature"))
        return S.semantic_map(arm)
    if kind == "morphs":
        arm = S.find_armature(args.get("armature"))
        out = []
        for o in S.model_meshes(arm):
            sk = o.data.shape_keys
            if sk:
                out += [{"mesh": o.name, "name": kb.name} for kb in list(sk.key_blocks)[1:]]
        return out
    if kind == "cameras":
        return [{"name": o.name, "lens": o.data.lens, "loc": sc.world(o).translation} for o in scene.objects
                if o.type == "CAMERA"]
    if kind == "markers":
        return [{"name": m.name, "frame": m.frame, "camera": m.camera.name if m.camera else None}
                for m in sorted(scene.timeline_markers, key=lambda m: m.frame)]
    if kind == "collections":
        return [{"name": c.name, "objects": len(c.objects)} for c in sc.collections]
    if kind == "actions":
        return [{"name": a.name, "fcurves": len(a.fcurves), "range": list(a.frame_range)} for a in sc.actions]
    if kind == "objects":
        return [{"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None,
                 "hide_render": o.hide_render} for o in scene.objects]
    if kind == "materials":                          # `match`: the name a [vector] materials rule matches
        users = {}
        for o in scene.objects:
            for s in getattr(o, "material_slots", ()):
                if s.material is not None and o.name not in users.setdefault(s.material.name, []):
                    users[s.material.name].append(o.name)
        return [{"name": n, "match": SS.vector_name(n), "objects": obs} for n, obs in users.items()]
    raise ValueError(f"unknown kind {kind!r}: armatures bones semantic morphs cameras markers collections actions "
                     f"objects materials")


# ================================================================================================ columns
class PerFrame(Exception):
    """A form the columns do not evaluate (or not to mathutils' bit): the expression is evaluated frame by frame."""


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def _no_attr(name, what):
    """A name a column does not give: Python's own protocols (dunders) are absent; anything else is a form the frame
    by frame evaluation answers."""
    if name.startswith("__"):
        raise AttributeError(name)
    raise PerFrame(f"{what}.{name}")



class _Col:
    """One value a frame: `a` [F, ...]. Truth, conversion to numpy or to a number, and anything not defined below are
    PerFrame (a per-frame evaluation decides them, as Python would)."""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def __bool__(self):
        raise PerFrame("truth of a column")

    def __array__(self, *_, **__):
        raise PerFrame("a column as an array")

    def __float__(self):
        raise PerFrame("a column as a number")

    __int__ = __index__ = __float__

    def __getattr__(self, name):
        _no_attr(name, type(self).__name__)

    def __iter__(self):
        return (self[i] for i in range(self.a.shape[1]))

    def row(self, i):
        raise NotImplementedError


class Num(_Col):
    """A number a frame (float64, int64 or bool [F]): Python's arithmetic on floats, element by element."""
    __slots__ = ()

    @staticmethod
    def _o(o):
        if isinstance(o, Num):
            return o.a
        if _number(o) or isinstance(o, bool):
            return o
        raise PerFrame(f"a number and {type(o).__name__}")

    def _op(self, o, fn):
        if isinstance(o, (Vec, Mat)):
            return NotImplemented
        return Num(fn(self.a, self._o(o)))

    def __add__(self, o):
        return self._op(o, np.add)

    def __radd__(self, o):
        return self._op(o, lambda a, b: np.add(b, a))

    def __sub__(self, o):
        return self._op(o, np.subtract)

    def __rsub__(self, o):
        return self._op(o, lambda a, b: np.subtract(b, a))

    def __mul__(self, o):
        return self._op(o, np.multiply)

    def __rmul__(self, o):
        return self._op(o, lambda a, b: np.multiply(b, a))

    def _div(self, num, den):
        den = np.asarray(den)
        if (den == 0).any():
            raise PerFrame("division by zero")              # Python raises: per frame, it does
        return np.true_divide(num, den)

    def __truediv__(self, o):
        if isinstance(o, (Vec, Mat)):
            return NotImplemented
        return Num(self._div(self.a, self._o(o)))

    def __rtruediv__(self, o):
        return Num(self._div(self._o(o), self.a))

    def __pow__(self, o):
        if o == 2 and not isinstance(o, Num):
            return Num(self.a * self.a)                      # x ** 2 is x * x correctly rounded
        raise PerFrame("a power other than 2")

    def __neg__(self):
        return Num(-self.a)

    def __pos__(self):
        return self

    def __abs__(self):
        return Num(np.abs(self.a))

    def __lt__(self, o):
        return self._op(o, np.less)

    def __le__(self, o):
        return self._op(o, np.less_equal)

    def __gt__(self, o):
        return self._op(o, np.greater)

    def __ge__(self, o):
        return self._op(o, np.greater_equal)

    def __eq__(self, o):
        return self._op(o, np.equal)

    def __ne__(self, o):
        return self._op(o, np.not_equal)

    __hash__ = None

    def row(self, i):
        return self.a[i].item()


class Vec(_Col):
    """A vector a frame ([F, n] float32): mathutils' Vector arithmetic to the bit."""
    __slots__ = ()

    def _same(self, o):
        if isinstance(o, Vec) and o.a.shape[1] == self.a.shape[1]:
            return o.a
        raise PerFrame(f"a vector and {type(o).__name__}")

    def _scalar(self, o):
        """A number a frame as mathutils takes it: rounded to a 32-bit float."""
        if isinstance(o, Num) and o.a.dtype != bool:
            return o.a.astype(F32)[:, None]
        if _number(o):
            return F32(o)
        raise PerFrame(f"a vector times {type(o).__name__}")

    def __add__(self, o):
        return Vec(self.a + self._same(o))

    def __sub__(self, o):
        return Vec(self.a - self._same(o))

    def __neg__(self):
        return Vec(-self.a)

    def __pos__(self):
        return self

    def __mul__(self, o):
        return Vec(self.a * self._scalar(o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        k = self._scalar(o)
        if np.any(k == 0):
            raise PerFrame("division by zero")
        return Vec(self.a * (F32(1) / k))                   # mathutils multiplies by the 32-bit reciprocal

    def __matmul__(self, o):
        return self.dot(o)

    def dot(self, o):
        return Num(X32.dot(self.a, self._same(o)))

    def cross(self, o):
        if self.a.shape[1] != 3:
            raise PerFrame("cross of a vector that is not 3D")
        return Vec(X32.cross(self.a, self._same(o)))

    @property
    def length(self):
        if self.a.shape[1] != 3:
            raise PerFrame("length of a vector that is not 3D")
        return Num(X32.length(self.a))

    def copy(self):
        return self

    def __getitem__(self, i):
        if not isinstance(i, int) or isinstance(i, bool):
            raise PerFrame("a vector's slice")
        return Num(self.a[:, i].astype(np.float64))          # IndexError past its end, as mathutils

    x = property(lambda self: self[0])
    y = property(lambda self: self[1])
    z = property(lambda self: self[2])
    w = property(lambda self: self[3])

    def __len__(self):
        return self.a.shape[1]

    def __eq__(self, o):
        raise PerFrame("vector comparison")

    __hash__ = None

    def row(self, i):
        return xf.Vector(self.a[i].tolist())


class Mat(_Col):
    """A 4x4 matrix a frame ([F, 4, 4] float32): mathutils' Matrix @ Matrix and Matrix @ Vector to the bit."""
    __slots__ = ()

    def __matmul__(self, o):
        if isinstance(o, Mat):
            return Mat(xf.matmul(self.a, o.a))
        if isinstance(o, Vec) and o.a.shape[1] == 3:
            return Vec(xf.matvec(self.a, o.a))
        raise PerFrame(f"a matrix @ {type(o).__name__}")

    @property
    def translation(self):
        return Vec(np.ascontiguousarray(self.a[:, :3, 3]))

    def copy(self):
        return self

    def __getitem__(self, i):
        if not isinstance(i, int) or isinstance(i, bool):
            raise PerFrame("a matrix's slice")
        return Vec(np.ascontiguousarray(self.a[:, i]))

    def __len__(self):
        return 4

    def row(self, i):
        return xf.Matrix(self.a[i].tolist())


def _vec(x, F):
    """A point as `Vector(x)` takes it: a column as it is, numbers rounded to 32 bits for every frame."""
    if isinstance(x, Vec):
        return x
    if isinstance(x, _Col):
        raise PerFrame(f"a point from {type(x).__name__}")
    v = np.asarray([float(c) for c in x], F32)              # a constant (a list, a tuple, a Vector)
    return Vec(np.broadcast_to(v, (F, len(v))))


def _rows(v, i):
    """Frame i's value of a result built of columns (lists and tuples of them too)."""
    if isinstance(v, _Col):
        return v.row(i)
    if isinstance(v, (list, tuple)):
        return type(v)(_rows(x, i) for x in v)
    return v


def _has_col(v):
    return isinstance(v, _Col) or (isinstance(v, (list, tuple)) and any(_has_col(x) for x in v))


def _check_plain(v):
    """A result the columns may give: columns, numbers, None, strings, lists and tuples of them; anything else (a view,
    a handle) prints per frame (its repr names the frame's thing)."""
    if isinstance(v, (_Col, bool, int, float, str)) or v is None:
        return
    if isinstance(v, (list, tuple)):
        for x in v:
            _check_plain(x)
        return
    raise PerFrame(f"a result of type {type(v).__name__}")


# ================================================================================================ the views
class BoneCol:
    """`bone(NAME[, armature])` over the frames: world-space columns of a posed bone."""

    def __init__(self, space, arm, name):
        self.space, self.arm, self.name = space, arm, S.resolve_bone(arm, name)
        space.want_bone(arm, self.name)

    @property
    def head(self):
        A, h, _, _ = self.space.bone(self.arm, self.name)
        return Vec(xf.matvec(A, h))

    @property
    def tail(self):
        A, _, t, _ = self.space.bone(self.arm, self.name)
        return Vec(xf.matvec(A, t))

    @property
    def center(self):
        return (self.head + self.tail) / 2

    @property
    def length(self):
        return (self.tail - self.head).length

    @property
    def matrix(self):
        A, _, _, M = self.space.bone(self.arm, self.name)
        return Mat(xf.matmul(A, M))

    def __getattr__(self, name):
        _no_attr(name, "bone")

    def __repr__(self):
        return f"<bone {self.name}>"


class ObjCol:
    """`obj(NAME)` (or `cam()`: the active camera of each frame) over the frames."""

    def __init__(self, space, obs):
        self.space, self.obs = space, obs                   # obs: [F] object handles (one object: the same)
        self.names = list(dict.fromkeys(o.name for o in obs))
        for n in self.names:
            space.want_obj(n)

    @property
    def matrix(self):
        if len(self.names) == 1:
            return Mat(self.space.world(self.names[0]))
        return Mat(np.stack([self.space.world(o.name)[i] for i, o in enumerate(self.obs)]))

    @property
    def loc(self):
        return self.matrix.translation

    @property
    def visible(self):
        if len(self.names) == 1:
            return Num(~self.space.hidden(self.names[0]))
        return Num(np.array([not self.space.hidden(o.name)[i] for i, o in enumerate(self.obs)]))

    def __getattr__(self, name):
        _no_attr(name, "obj")

    def __repr__(self):
        if len(self.names) != 1:
            raise PerFrame("the cut's cameras by name")
        return f"<object {self.names[0]}>"


class BoneRow:
    """A posed bone on frame i of the space (mkmmd.blender.scene.BoneView's values, from the sampled rows)."""

    def __init__(self, space, arm, name, i):
        self.space, self.arm, self.name, self.i = space, arm, S.resolve_bone(arm, name), i
        space.want_bone(arm, self.name)

    @property
    def head(self):
        A, h, _, _ = self.space.bone(self.arm, self.name)
        return xf.Vector(xf.matvec(A[self.i], h[self.i]).tolist())

    @property
    def tail(self):
        A, _, t, _ = self.space.bone(self.arm, self.name)
        return xf.Vector(xf.matvec(A[self.i], t[self.i]).tolist())

    @property
    def center(self):
        return (self.head + self.tail) / 2

    @property
    def dir(self):
        return (self.tail - self.head).normalized()

    @property
    def length(self):
        return (self.tail - self.head).length

    @property
    def matrix(self):
        A, _, _, M = self.space.bone(self.arm, self.name)
        return xf.Matrix(xf.matmul(A[self.i], M[self.i]).tolist())

    @property
    def quat(self):
        return self.matrix.to_quaternion()

    @property
    def local_quat(self):
        self.space.goto(self.i)
        return xf.Quaternion(tuple(self.arm.pose.bones[self.name].rotation_quaternion))

    def __repr__(self):
        return f"<bone {self.name}>"


class ObjRow:
    """An object on frame i of the space (mkmmd.blender.scene.ObjView's values, from the sampled rows)."""

    def __init__(self, space, ob, i):
        self.space, self.ob, self.name, self.i = space, ob, ob.name, i
        space.want_obj(ob.name)

    @property
    def matrix(self):
        return xf.Matrix(self.space.world(self.name)[self.i].tolist())

    @property
    def loc(self):
        return self.matrix.translation.copy()

    @property
    def quat(self):
        return self.matrix.to_quaternion()

    @property
    def euler(self):
        return xf.Vector([math.degrees(a) for a in self.matrix.to_euler()])

    @property
    def dims(self):
        if _blender(self.space.sc):
            self.space.goto(self.i)
            return xf.Vector(tuple(self.ob.dimensions))
        box = np.asarray(self.space.bounds(self.ob)[self.i], F32)     # Blender's: the bounds' size times the scale
        scale = np.asarray(tuple(self.matrix.to_scale()), F32)
        return xf.Vector(((box.max(0) - box.min(0)) * scale).tolist())

    @property
    def bbox(self):
        if _blender(self.space.sc):
            self.space.goto(self.i)
            box = self.ob.bound_box
        else:
            box = self.space.bounds(self.ob)[self.i]
        m = self.matrix
        pts = [m @ xf.Vector(tuple(c)) for c in box]
        return [xf.Vector([min(p[i] for p in pts) for i in range(3)]),
                xf.Vector([max(p[i] for p in pts) for i in range(3)])]

    @property
    def visible(self):
        return not bool(self.space.hidden(self.name)[self.i])

    def __repr__(self):
        return f"<object {self.name}>"


# ================================================================================================ the space
NAMES = ("bone", "obj", "morph", "cam", "screen", "dist", "angle", "arm", "scene", "bpy", "np", "math", "Vector",
         "fps", "frame0", "frame", "t")
SCENE_NAMES = {"scene", "bpy", "arm"}        # read the scene where it stands: frame by frame, the scene on each


def active_cameras(sc, frames):
    """The scene camera on each of `frames` as a frame change leaves it: the camera of the last timeline marker at or
    before the frame (one with a camera), before the first such marker the first one's, with none the scene's."""
    marks = sorted(((m.frame, m.camera) for m in sc.scene.timeline_markers if m.camera is not None),
                   key=lambda fc: fc[0])
    if not marks:
        return [sc.scene.camera] * len(frames)
    at = np.array([f for f, _ in marks], np.float64)
    k = np.searchsorted(at, np.asarray(frames, np.float64), side="right") - 1
    return [marks[max(j, 0)][1] for j in k]


class Space:
    """mk's expression namespace over `frames` of the scene `sc` (module docstring). `arm_name`: the armature `bone()`
    and `morph()` mean without one; `project`: the project's job dict (fps, frame0, outputs). Everything the
    expressions name is sampled once for all frames (`want` them first: one `sc.sample` for all)."""

    def __init__(self, sc, frames, arm_name=None, project=None):
        self.sc = sc
        self.frames = list(frames)
        self.F = len(self.frames)
        self.arm_name = arm_name
        self.project = project if project is not None else (CTX["project"] or {})
        self._arms = {}
        self._pend = scn.Request()
        self._bones, self._world, self._hidden, self._shapes = {}, {}, {}, {}
        self._asked = set()
        self._cams = None
        self._at = None                                  # the frame index the scene was put on (`goto`)
        self._bounds = {}                                # natively: objects' evaluated bound boxes on the frames
        self._custom = {}                                # natively: objects' custom properties on the frames
        self.vectorised = self.per_frame = 0             # how the expressions were evaluated (counts)

    # ---------------------------------------------------------------- what is read
    def arm(self, name=None):
        key = name or self.arm_name
        if key not in self._arms:
            self._arms[key] = S.find_armature(key)
        return self._arms[key]

    def _ask(self, key, add):
        if key not in self._asked:
            self._asked.add(key)
            add()

    def want_bone(self, arm, name):
        self._ask(("bone", arm.name, name), lambda: self._pend.bones(arm, [name], matrix=True, head=True, tail=True))
        self._ask(("world", arm.name), lambda: self._pend.world(arm))

    def want_obj(self, name):
        self._ask(("world", name), lambda: self._pend.world(name))
        self._ask(("hidden", name), lambda: self._pend.hidden(name))

    def want_morph(self, arm, name):
        for o in S.morph_holders(arm):
            sk = o.data.shape_keys
            if sk and name in sk.key_blocks:
                self._ask(("shape", o.name, name), lambda: self._pend.shapes(o, [name]))
                return o.name
        raise KeyError(f"morph {name!r} not found on {arm.name}")

    def want_cameras(self):
        if self._cams is None:
            self._cams = active_cameras(self.sc, self.frames)
            for c in self._cams:
                if c is not None:
                    self.want_obj(c.name)
        return self._cams

    def want(self, expr):
        """Ask for what `expr` names with constant arguments (bone, obj, morph, cam, screen), so that one sample reads
        all of it."""
        for node in ast.walk(ast.parse(expr, mode="eval")):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            args = [a.value if isinstance(a, ast.Constant) else ... for a in node.args]
            if any(a is ... for a in args) or node.keywords:
                continue
            try:
                fn = node.func.id
                if fn == "bone" and 1 <= len(args) <= 2:
                    arm = self.arm(args[1] if len(args) == 2 else None)
                    self.want_bone(arm, S.resolve_bone(arm, args[0]))
                elif fn == "obj" and len(args) == 1:
                    self.want_obj(args[0])
                elif fn == "morph" and 1 <= len(args) <= 2:
                    self.want_morph(self.arm(args[1] if len(args) == 2 else None), args[0])
                elif fn in ("cam", "screen"):
                    self.want_cameras()
            except (KeyError, TypeError):
                pass                                     # the evaluation names the error

    def _fetch(self):
        if not self._pend:
            return
        req, self._pend = self._pend, scn.Request()
        self.take(self.sc.sample(req, self.frames), req)

    def into(self, req):
        """Move what the space was asked for into `req`, a request its caller samples on the same frames (then `take`
        what it read): a walk that reads for the expressions too, no second one."""
        d = self._pend.describe()
        for o in d["world"]:
            req.world(o)
        for a, names, mat, head, tail in d["bones"]:
            req.bones(a, names, matrix=mat, head=head, tail=tail)
        for o in d["hidden"]:
            req.hidden(o)
        for o, names in d["shapes"]:
            req.shapes(o, names)
        self._pend = scn.Request()

    def take(self, got, req):
        """Keep what `got` (sampled for `req` on the space's frames) read."""
        d = req.describe()
        for o in d["world"]:
            self._world[o] = got.matrix_world(o)
        for a, _, _, head, tail in d["bones"]:
            if head and tail:
                b = got.bones(a)
                for j, n in enumerate(b.names):
                    self._bones[(a, n)] = (b.head[:, j], b.tail[:, j], b.matrix[:, j])
        for o in d["hidden"]:
            self._hidden[o] = np.asarray(got.hide_render(o), bool)
        for o, _ in d["shapes"]:
            s = got.shapes(o)
            for j, n in enumerate(s.names):
                self._shapes[(o, n)] = s.value[:, j]

    def bone(self, arm, name):
        """(armature world [F, 4, 4], head, tail [F, 3], matrix [F, 4, 4]) float32, the bone's in armature space."""
        self.want_bone(arm, name)
        self._fetch()
        return (self._world[arm.name],) + self._bones[(arm.name, name)]

    def world(self, name):
        self.want_obj(name)
        self._fetch()
        return self._world[name]

    def hidden(self, name):
        self.want_obj(name)
        self._fetch()
        return self._hidden[name]

    def morph(self, arm, name):
        holder = self.want_morph(arm, name)
        self._fetch()
        return self._shapes[(holder, name)]

    def bounds(self, ob):
        """Natively, `ob`'s evaluated bound box [F, 8, 3] on every frame, read once with no frame change
        (mkmmd.native.checks.bounds_over: what `sc.bounds` gives with the scene on the frame)."""
        if ob.name not in self._bounds:
            from ..native.checks import bounds_over
            self._bounds[ob.name] = bounds_over(self.sc, [ob], self.frames)[:, 0]
        return self._bounds[ob.name]

    def goto(self, i):
        """Put the scene on frame i (a read of what the scene stores where it stands)."""
        if self._at == i:
            return
        f = self.frames[i]
        if _blender(self.sc):
            import bpy
            fi = int(math.floor(f))
            bpy.context.scene.frame_set(fi, subframe=float(f) - fi)
        else:
            if float(f) != int(f):
                raise ValueError(f"frame {f}: the native scene stands on whole frames only")
            self.sc.goto(int(f))
        self._at = i

    def output_size(self, cam):
        """The picture (w, h) a camera is made for: its output's size when it is a shot camera of one of the
        project's outputs (the shot table), else the scene's resolution (mkmmd.blender.fisheye.output_size)."""
        sizes = {o["name"]: o["size"] for o in self.project.get("outputs") or []}
        for e in S.shot_table(self.sc.scene):
            for out, name in e["cameras"].items():
                if cam is not None and name == cam.name and out in sizes:
                    return tuple(sizes[out])
        r = self.sc.scene.render
        return r.resolution_x, r.resolution_y

    def _camera(self, camera):
        return [self.sc.objects[camera]] * self.F if camera else self.want_cameras()

    # ---------------------------------------------------------------- the namespaces
    def _common(self):
        proj = self.project
        sc = self.sc
        ns = {"np": np, "math": math, "fps": proj.get("fps"), "frame0": proj.get("frame0"),
              "arm": self.arm, "scene": sc.scene}
        if _blender(sc):
            import bpy
            ns["bpy"] = bpy
        return ns

    def columns(self):
        """The namespace whose names give columns (one value a frame)."""
        F = self.F
        proj = self.project

        def dist(a, b):
            return (_vec(a, F) - _vec(b, F)).length

        def angle(a, b):
            raise PerFrame("angle")

        def screen(p, camera=None):
            cams = self._camera(camera)
            P = _vec(p, F).a
            out = np.empty((F, 3), F32)
            by = {}
            for i, c in enumerate(cams):
                if c is None:
                    raise PerFrame("no camera")
                by.setdefault(c.name, []).append(i)
            for name, rows in by.items():
                c = self.sc.objects[name]
                got = self.sc.view(c, [self.frames[i] for i in rows], P[rows].astype(np.float64),
                                   self.output_size(c))
                out[rows] = np.asarray(got, np.float64).astype(F32)   # mathutils' Vector of it
            return Vec(out)

        def vector(x=None):
            if isinstance(x, Vec):
                return x
            if _has_col(x):
                raise PerFrame("a Vector of columns")
            return xf.Vector() if x is None else xf.Vector(x)

        fr = np.asarray(self.frames)
        frame = Num(fr.astype(np.int64) if np.all(np.mod(fr, 1) == 0) else fr.astype(np.float64))
        ns = self._common()
        ns.update({"Vector": vector, "bone": lambda name, armature=None: BoneCol(self, self.arm(armature), name),
                   "obj": lambda name: ObjCol(self, [self.sc.objects[name] if isinstance(name, str) else name] * F),
                   "morph": lambda name, armature=None: Num(self.morph(self.arm(armature), name).astype(np.float64)),
                   "cam": lambda: ObjCol(self, self.want_cameras()), "screen": screen, "dist": dist,
                   "angle": angle, "frame": frame,
                   "t": (frame - proj["frame0"]) / proj["fps"] if proj.get("fps") else None})
        return ns

    def row(self, i, ns=None):
        """The namespace on frame i: values (xf: mathutils' in Blender) from the sampled rows."""
        sc = self.sc
        proj = self.project
        cams = None

        def camera_of(camera):
            nonlocal cams
            if camera:
                return sc.objects[camera]
            if cams is None:
                cams = self.want_cameras()
            return cams[i]

        def screen(p, camera=None):
            c = camera_of(camera)
            got = sc.view(c, [self.frames[i]], np.asarray([tuple(p)], np.float64), self.output_size(c))
            return xf.Vector(np.asarray(got, np.float64)[0].astype(F32).tolist())

        def dist(a, b):
            return (xf.Vector(a) - xf.Vector(b)).length

        def angle(a, b):
            return math.degrees(xf.Vector(a).angle(xf.Vector(b)))

        f = self.frames[i]
        ns = ns if ns is not None else self._common()
        ns.update({"Vector": xf.Vector, "bone": lambda name, armature=None: BoneRow(self, self.arm(armature), name, i),
                   "obj": lambda name: ObjRow(self, sc.objects[name] if isinstance(name, str) else name, i),
                   "morph": lambda name, armature=None: float(self.morph(self.arm(armature), name)[i]),
                   "cam": lambda: ObjRow(self, camera_of(None), i), "screen": screen, "dist": dist, "angle": angle,
                   "frame": f, "t": (f - proj["frame0"]) / proj["fps"] if proj.get("fps") else None})
        if not _blender(sc):
            ns["bpy"] = _NativeBpy(self, i)
        return ns

    def custom(self, ob, key):
        """Natively, custom property `key` of object `ob` on every frame ([F] values, or the one stored value of a
        property that is not a number): an object's numeric properties are read in one `sc.sample` over the frames."""
        got = self._custom.get(ob.name)
        if got is None:
            vals = {k: ob[k] for k in ob.keys()}
            num = [k for k, v in vals.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            req = scn.Request()
            for k in num:
                req.prop(ob, k)
            col = self.sc.sample(req, self.frames) if num else None
            got = self._custom[ob.name] = {k: ([int(x) if isinstance(v, int) else float(x) for x in col.prop(ob, k)]
                                               if k in num else [v] * self.F) for k, v in vals.items()}
        return got[key]

    # ---------------------------------------------------------------- evaluation
    def values(self, expr):
        """The expression's value on every frame (a list, one a frame: Vectors, numbers, lists of them ...)."""
        code = compile(expr, "<mk q>", "eval")
        names = {n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)}
        self.want(expr)
        if not (names & SCENE_NAMES) and self.F:
            try:
                v = eval(code, self.columns())  # noqa: S307 - the caller's own expression
                _check_plain(v)
                out = [_rows(v, i) for i in range(self.F)] if _has_col(v) else [v] * self.F
                self.vectorised += 1
                return out
            except PerFrame:
                pass
            except Exception:  # noqa: BLE001 - the frame-by-frame evaluation below raises it, as mk q did
                pass
        self.per_frame += 1
        out = []
        for i in range(self.F):
            if names & (SCENE_NAMES if _blender(self.sc) else SCENE_NAMES - {"bpy"}):   # natively `bpy` goes itself
                self.goto(i)
            out.append(eval(code, self.row(i)))  # noqa: S307
        return out


def _namespace(arm_name, sc=None):
    """mk's namespace on the scene where it stands (a caller that walks frames itself and sets `frame`): Blender's
    evaluated reads in Blender (mkmmd.blender.scene's views), natively the values on the scene's frame."""
    sc = sc or scn.current()
    if not _blender(sc):
        return Space(sc, [sc.frame_current], arm_name).row(0)
    import bpy
    from mathutils import Vector

    from . import fisheye as FE
    bsc = bpy.context.scene
    proj = CTX["project"] or {}
    arms = {}

    def arm(name=None):
        key = name or arm_name
        if key not in arms:
            arms[key] = S.find_armature(key)
        return arms[key]

    def bone(name, armature=None):
        return S.BoneView(arm(armature), name)

    def obj(name):
        return S.ObjView(name)

    def morph(name, armature=None):
        return S.morph_value(arm(armature), name)

    def screen(p, camera=None):                     # a shot camera at its own output's size: the picture's aspect counts
        cam = bpy.data.objects[camera] if camera else bsc.camera
        return FE.view(bsc, cam, p, FE.output_size(bsc, cam))   # world_to_camera_view's (x, y, depth); a fisheye: distance

    def dist(a, b):
        return (Vector(a) - Vector(b)).length

    def angle(a, b):
        return math.degrees(Vector(a).angle(Vector(b)))

    return {"bpy": bpy, "np": np, "math": math, "Vector": Vector, "scene": bsc, "arm": arm, "bone": bone, "obj": obj,
            "morph": morph, "screen": screen, "dist": dist, "angle": angle, "cam": lambda: S.ObjView(bsc.camera),
            "fps": proj.get("fps"), "frame0": proj.get("frame0")}


class _NativeBpy:
    """Natively, `bpy` in an expression on frame i of a Space: `bpy.data.objects[name]`'s custom properties
    (`[key]`, `.get`, `keys`) are the scene's values on that frame read once for all the frames (Space.custom: no
    frame change); any other read puts the scene on the frame first (Space.goto) and reads the native model, as
    Blender's `bpy` reads where the scene stands."""

    def __init__(self, space, i):
        self._space, self._i = space, i

    @property
    def data(self):
        return _NativeData(self._space, self._i)

    @property
    def context(self):
        from types import SimpleNamespace
        self._space.goto(self._i)
        return SimpleNamespace(scene=self._space.sc.scene)


class _NativeData:
    def __init__(self, space, i):
        self._space, self._i = space, i

    @property
    def objects(self):
        return _NativeObjects(self._space, self._i)

    def __getattr__(self, name):
        self._space.goto(self._i)
        return getattr(self._space.sc.m, name)


class _NativeObjects:
    def __init__(self, space, i):
        self._space, self._i = space, i

    def __contains__(self, name):
        return name in self._space.sc.m.objects

    def __getitem__(self, name):
        return _NativeObject(self._space, self._space.sc.m.objects[name], self._i)

    def get(self, name, default=None):
        return self[name] if name in self else default

    def __iter__(self):
        return (_NativeObject(self._space, ob, self._i) for ob in self._space.sc.m.objects)

    def __len__(self):
        return len(self._space.sc.m.objects)


class _NativeObject:
    def __init__(self, space, ob, i):
        self._space, self._ob, self._i = space, ob, i

    def __getitem__(self, key):
        if key not in self._ob.keys():
            raise KeyError(key)
        return self._space.custom(self._ob, key)[self._i]

    def get(self, key, default=None):
        return self[key] if key in self._ob.keys() else default

    def keys(self):
        return self._ob.keys()

    def __contains__(self, key):
        return key in self._ob.keys()

    def __getattr__(self, name):
        self._space.goto(self._i)
        return getattr(self._ob, name)


@op("q")
def query(args, sc=None, project=None):
    """`expr` on `frames` (one evaluation over all of them where its form allows: module docstring)."""
    sc = sc or scn.current()
    space = Space(sc, args["frames"], args.get("armature"), project)
    keep = sc.frame_current
    try:
        values = space.values(args["expr"])
    finally:
        if space._at is not None and _blender(sc):
            sc.goto(keep)
    return {"frames": args["frames"], "values": values,
            "evaluated": "columns" if space.vectorised else "frame by frame"}
