"""The native build's stamp: which of a native build's stages would make again what they made last time, so that
`mk build --native` runs only the first stage whose inputs changed and the stages after it, and restores the others'
results (docs/native_build.md: "The stamp").

**What a stage read** (its `Trace`, recorded while it runs):

- *mk.toml*: every value it looked at through `ctx.data` (the Project's `data` is the same tables). The tables are
  recording views (`_D`, `_L`: dict and list subclasses holding the same values) that note each read by its path
  (`("pose", "rin", "hands", "L", "at")`) and how: a value (`v`), a container's type (`t`), whether a key is there
  (`p`), a dict's keys in order (`k`), a length (`n`), or the whole of it (`w`: a comparison, a copy, repr, pickling,
  `in` on a list). What the stage WROTE into the tables (`[[move.*]]` writes `[pose.*]` and `[perform.*]`) is logged
  in order and replayed: on the next build's tables before the stages after it are checked, and on the restored
  context.
- *Files*: every file this process's Python opened for reading (the audit hook's "open"), stat'ed (`os.stat`,
  `os.lstat`: `exists`, `isfile`, `getmtime`, pathlib's), every folder it listed, and the executables it started
  with the files their arguments name; each stamped when the stage ends (a file: size and mtime, and at the build's
  end its content's fingerprint; a folder: that it is one; a listing: its names; a path: absent).
- *Code*: every Python file a function of which started during the stage (sys.monitoring's PY_START, once per code
  object a stage), stamped as files are.
- *Before the first stage* (`SETUP`): the context's own reads (`[scene]`, `[look]`), START, the mkr-rig library and
  binaries, the extension modules loaded. Hashed whole (`_global`): the project as the job gives it but its tables,
  the job's arguments (stages, out, cache), the configuration, the MK_* environment (but QUIET_ENV) and Python.

**The rule.** The next build compares, in the stages' order, each stage's trace with what is there now (a file
whose mtime moved but whose content is the same is the same), the tables seen through the writes of the stages
before it. The first stage with a difference (and the reason: the path, file or code that changed) runs, and every
stage after it. A stage whose made files (`.scene`, `.bake`, `.wear`, `.cloth` beside the out) changed since runs
too. Nothing changed: the last report, nothing run. No stamp, another job key, `--force`: everything runs (and a new
stamp is written).

**What is kept** (`keep`): after a stage that cost at least KEEP_FLOOR CPU seconds since the last keep (and
KEEP_RATIO times what the last keep cost), the native scene (`sc.save`, the scene file with its hand-over), the
context's state (`mkmmd.native.build.state_out`: every attribute the stages left on ctx), what the native scene and
its model hold in memory beyond the scene file (`_scene_extras`: the materials' hand-over `Material.lit`, custom
properties' UI data, F-curve flags, part inputs...), the log so far; after `save`, a reflinked copy of the saved scene
file. A build whose first changed stage is S starts from the last kept stage before S (`restore`): the scene file
read, the state set, the tables' writes replayed, the stages between run again. `restore_check` (on with
`--verify-stamps`, or MK_NATIVE_KEEP=check) restores each keep at once into a fresh scene and context and compares
them with the live build, so that state the keep does not carry is named, not found by luck.

**What a stage must do so that its reads are traced**: read the project's tables through `ctx.data` (or
`ctx.project_obj.data`), never a copy taken before the build; open files from Python (a path handed to native code
or a subprocess unread by Python is traced only when it is a part's file (its part.json is read) or names a file in
the subprocess's arguments); keep nothing in module globals from one stage to the next (only `ctx` and the scene
carry a stage's result); write into the tables only through `ctx.data`."""
import contextlib
import hashlib
import io
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time

VERSION = 1
FOLDER = "build"                  # in the project's cache (mkmmd.core.buildstamp's folder)
SETUP = ""                        # the trace of what the build read before its first stage
SYSTEM = ("/proc", "/sys", "/dev", "/run")
QUIET_ENV = {"MK_STAGE_DUMPS", "MK_STAGE_DUMPS_SCENES", "MK_STAGE_DUMPER", "MK_STAGE_PROFILE", "MK_KEEP_JOBS",
             "MK_PART_TIMEOUT", "MK_NATIVE_STAMPS", "MK_NATIVE_KEEP",
             "MK_NATIVE_FROM", "MK_BUILD"}  # MK_* variables that change no result
KEEP_ALL = "MK_NATIVE_KEEP"       # "all": a keep after every stage (to prove each restore boundary); "check": each
                                  # keep made restored at once and compared with the live build (`restore_check`);
                                  # "all,check": both
FROM = "MK_NATIVE_FROM"           # a stage: run from it as if its reads changed (restored from the keep before it)
SWITCH = "MK_NATIVE_STAMPS"      # "1" / "0": stamps on / off, whatever the user config's `native_stamps` says
SIDECARS = (".scene", ".bake", ".wear", ".cloth")   # what a native build makes beside its out
KEEP_FLOOR = 3.0                  # CPU seconds since the last keep below which a stage's result is not kept
KEEP_RATIO = 5.0                  # ... nor below this many times the last keep's CPU seconds
NOT_KEPT = ("clip", "bake")       # stages after which nothing is kept (save: its scene file, copied)
MISSING = ("missing",)

_CUR = None                       # the Trace of the stage running (None: not recording)
_ACTIVE = None                    # the Build being traced (the audit hook's and os.stat's)
_ROOT = None                      # the build's tables (the root view)
_KEEP = False                     # pickling or unpickling a kept state: views by their path (`_reattach`)


# ------------------------------------------------------------------------------------------------- the tables
def _leaf(v):
    """What a read of a value keeps: its type and repr (exact for numbers and strings), else a digest."""
    t = type(v)
    if t is str or t is int or t is float or t is bool or v is None:
        return (t.__name__, repr(v))
    return ("x", _digest(v))


def _plain(x):
    """`x` with every view a plain dict or list (their children too)."""
    t = type(x)
    if t is _D or t is dict:
        return {k: _plain(v) for k, v in dict.items(x)}
    if t is _L or t is list:
        return [_plain(v) for v in list.__iter__(x)]
    return x


def _digest(x):
    """A digest of the value `x` (views as plain values): pickled without the memo, so that equal values give equal
    bytes whatever objects they share."""
    buf = io.BytesIO()
    p = pickle.Pickler(buf, 4)
    p.fast = True
    try:
        p.dump(_plain(x))
        b = buf.getvalue()
    except Exception:  # noqa: BLE001 - a value that does not pickle: its repr
        b = repr(_plain(x)).encode("utf-8", "surrogateescape")
    return hashlib.sha1(b).hexdigest()


def _note(path, kind, value):
    t = _CUR
    if t is not None:
        k = (path, kind)
        if k not in t.tables:
            t.tables[k] = value


def _val(path, v):
    """A read of the value `v` at `path`: its leaf, or the type of a container (its own reads go deeper)."""
    t = _CUR
    if t is None:
        return
    tv = type(v)
    if tv is _D or tv is _L:
        k = (path, "t")
        if k not in t.tables:
            t.tables[k] = "d" if tv is _D else "l"
    else:
        k = (path, "v")
        if k not in t.tables:
            t.tables[k] = _leaf(v)


def _whole(view):
    t = _CUR
    if t is not None:
        k = (view._p, "w")
        if k not in t.tables:
            t.tables[k] = _digest(view)


def _keys(view):
    t = _CUR
    if t is not None:
        k = (view._p, "k")
        if k not in t.tables:
            t.tables[k] = tuple(dict.keys(view))


def _write(op, path, *args):
    t = _CUR
    if t is not None:
        t.writes.append((op, path, pickle.dumps(_plain(args), 4)))


def _wrap(v, path):
    """`v` as a view at `path` (dicts and lists, their children too); anything else as it is."""
    t = type(v)
    if t is dict or t is _D:
        d = _D()
        d._p = path
        dict.update(d, {k: _wrap(x, path + (k,)) for k, x in dict.items(v)})
        return d
    if t is list or t is _L:
        a = _L()
        a._p = path
        list.extend(a, [_wrap(x, path + (i,)) for i, x in enumerate(list.__iter__(v))])
        return a
    return v


def _repath(v, path):
    t = type(v)
    if t is _D:
        v._p = path
        for k, x in dict.items(v):
            _repath(x, path + (k,))
    elif t is _L:
        v._p = path
        for i, x in enumerate(list.__iter__(v)):
            _repath(x, path + (i,))


def wrap(data):
    """mk.toml's tables (a plain dict) as the recording view the build reads (the build's root: `_reattach`)."""
    global _ROOT
    _ROOT = _wrap(data, ())
    return _ROOT


def _reattach(path, plain):
    """A view a kept state held, restored: the build's own tables at `path` (what the stage that kept it saw through
    the same dict, the writes of the stages before replayed), else a plain copy of what it held."""
    node = _ROOT
    for k in path:
        if type(node) is _D and dict.__contains__(node, k):
            node = dict.__getitem__(node, k)
        elif type(node) is _L and type(k) is int and 0 <= k < list.__len__(node):
            node = list.__getitem__(node, k)
        else:
            return plain
    return node if isinstance(node, type(plain)) else plain


class _D(dict):
    """A dict of mk.toml's tables noting what is read of it (module docstring)."""
    __slots__ = ("_p",)

    def __getitem__(self, k):
        try:
            v = dict.__getitem__(self, k)
        except KeyError:
            _note(self._p + (k,), "p", False)
            raise
        _val(self._p + (k,), v)
        return v

    def get(self, k, default=None):
        if dict.__contains__(self, k):
            v = dict.__getitem__(self, k)
            _val(self._p + (k,), v)
            return v
        _note(self._p + (k,), "p", False)
        return default

    def __contains__(self, k):
        r = dict.__contains__(self, k)
        _note(self._p + (k,), "p", r)
        return r

    def __iter__(self):
        _keys(self)
        return dict.__iter__(self)

    def __reversed__(self):
        _keys(self)
        return dict.__reversed__(self)

    def __len__(self):
        _note(self._p, "n", dict.__len__(self))
        return dict.__len__(self)

    def keys(self):
        _keys(self)
        return dict.keys(self)

    def values(self):
        self._each()
        return dict.values(self)

    def items(self):
        self._each()
        return dict.items(self)

    def _each(self):
        if _CUR is not None:
            _keys(self)
            p = self._p
            for k, v in dict.items(self):
                _val(p + (k,), v)

    def __eq__(self, other):
        _whole(self)
        return _plain(self) == _plain(other)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None

    def __repr__(self):
        _whole(self)
        return repr(_plain(self))

    def copy(self):
        _whole(self)
        return dict(dict.items(self))

    __copy__ = copy

    def __deepcopy__(self, memo):
        import copy
        _whole(self)
        return copy.deepcopy(_plain(self), memo)

    def __reduce_ex__(self, protocol):
        if _KEEP:                             # a kept state: the tables' own dict again when restored (`_reattach`)
            return _reattach, (self._p, _plain(self))
        _whole(self)
        return dict, (_plain(self),)

    def __or__(self, other):
        _whole(self)
        return dict(dict.items(self)) | other

    def __ror__(self, other):
        _whole(self)
        return other | dict(dict.items(self))

    @classmethod
    def fromkeys(cls, *a):
        return dict.fromkeys(*a)

    # writes: logged (`_write`) and replayed on the next build's tables
    def __setitem__(self, k, v):
        _write("set", self._p, k, v)
        dict.__setitem__(self, k, _wrap(v, self._p + (k,)))

    def __delitem__(self, k):
        _note(self._p + (k,), "p", dict.__contains__(self, k))
        if dict.__contains__(self, k):
            _write("del", self._p, k)
        dict.__delitem__(self, k)

    def setdefault(self, k, default=None):
        if dict.__contains__(self, k):
            v = dict.__getitem__(self, k)
            _val(self._p + (k,), v)
            return v
        _note(self._p + (k,), "p", False)
        self[k] = default
        return dict.__getitem__(self, k)

    def pop(self, k, *default):
        if dict.__contains__(self, k):
            v = dict.__getitem__(self, k)
            _note(self._p + (k,), "w", _digest(v))
            del self[k]
            return v
        _note(self._p + (k,), "p", False)
        return dict.pop(self, k, *default)

    def update(self, *a, **kw):
        for k, v in dict(*a, **kw).items():
            self[k] = v

    def __ior__(self, other):
        self.update(other)
        return self

    def popitem(self):
        _whole(self)
        r = dict.popitem(self)
        _write("replace", self._p, _plain(self))
        return r

    def clear(self):
        dict.clear(self)
        _write("replace", self._p, {})


class _L(list):
    """A list of mk.toml's tables noting what is read of it (module docstring)."""
    __slots__ = ("_p",)

    def __getitem__(self, i):
        if type(i) is slice:
            _whole(self)
            return list.__getitem__(self, i)
        n = list.__len__(self)
        j = i.__index__()
        if j < 0:
            j += n
            _note(self._p, "n", n)
        if not 0 <= j < n:
            _note(self._p, "n", n)
            raise IndexError("list index out of range")
        v = list.__getitem__(self, j)
        _val(self._p + (j,), v)
        return v

    def __len__(self):
        _note(self._p, "n", list.__len__(self))
        return list.__len__(self)

    def __iter__(self):
        _note(self._p, "n", list.__len__(self))
        if _CUR is None:
            return list.__iter__(self)
        return self._each()

    def _each(self):
        p = self._p
        for j, v in enumerate(list.__iter__(self)):
            _val(p + (j,), v)
            yield v

    def __reversed__(self):
        _whole(self)
        return list.__reversed__(self)

    def __contains__(self, x):
        _whole(self)
        return list.__contains__(self, x)

    def index(self, *a):
        _whole(self)
        return list.index(self, *a)

    def count(self, x):
        _whole(self)
        return list.count(self, x)

    def __eq__(self, other):
        _whole(self)
        return _plain(self) == _plain(other)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        _whole(self)
        return _plain(self) < _plain(other)

    def __le__(self, other):
        _whole(self)
        return _plain(self) <= _plain(other)

    def __gt__(self, other):
        _whole(self)
        return _plain(self) > _plain(other)

    def __ge__(self, other):
        _whole(self)
        return _plain(self) >= _plain(other)

    __hash__ = None

    def __repr__(self):
        _whole(self)
        return repr(_plain(self))

    def __add__(self, other):
        _whole(self)
        return list(list.__iter__(self)) + list(other)

    def __radd__(self, other):
        _whole(self)
        return list(other) + list(list.__iter__(self))

    def __mul__(self, n):
        _whole(self)
        return list(list.__iter__(self)) * n

    __rmul__ = __mul__

    def copy(self):
        _whole(self)
        return list(list.__iter__(self))

    __copy__ = copy

    def __deepcopy__(self, memo):
        import copy
        _whole(self)
        return copy.deepcopy(_plain(self), memo)

    def __reduce_ex__(self, protocol):
        if _KEEP:
            return _reattach, (self._p, _plain(self))
        _whole(self)
        return list, (_plain(self),)

    # writes
    def append(self, v):
        _write("append", self._p, v)
        list.append(self, _wrap(v, self._p + (list.__len__(self),)))

    def extend(self, it):
        for v in list(it):
            self.append(v)

    def __iadd__(self, it):
        self.extend(it)
        return self

    def __setitem__(self, i, v):
        if type(i) is slice:
            self._replace(lambda a: list.__setitem__(a, i, v))
            return
        n = list.__len__(self)
        j = i.__index__()
        if j < 0:
            j += n
        _note(self._p, "n", n)
        if not 0 <= j < n:
            raise IndexError("list assignment index out of range")
        _write("set", self._p, j, v)
        list.__setitem__(self, j, _wrap(v, self._p + (j,)))

    def _replace(self, do):
        """A write that moves or reads the whole list: done on a plain copy, the list replaced by it (logged so)."""
        _whole(self)
        a = list(list.__iter__(self))
        r = do(a)
        list.__setitem__(self, slice(None), [_wrap(x, ()) for x in a])
        _repath(self, self._p)
        _write("replace", self._p, a)
        return r

    def __delitem__(self, i):
        self._replace(lambda a: a.__delitem__(i))

    def __imul__(self, n):
        self._replace(lambda a: a.__imul__(n))
        return self

    def insert(self, i, v):
        self._replace(lambda a: a.insert(i, v))

    def pop(self, *i):
        return self._replace(lambda a: a.pop(*i))

    def remove(self, x):
        self._replace(lambda a: a.remove(x))

    def clear(self):
        self._replace(lambda a: a.clear())

    def sort(self, **kw):
        self._replace(lambda a: a.sort(**kw))

    def reverse(self):
        self._replace(lambda a: a.reverse())


def _at(root, path):
    """The value at `path` in plain tables, or MISSING."""
    node = root
    for k in path:
        if isinstance(node, dict):
            if k not in node:
                return MISSING
            node = node[k]
        elif isinstance(node, list):
            if type(k) is not int or not 0 <= k < len(node):
                return MISSING
            node = node[k]
        else:
            return MISSING
    return node


def _now(root, path, kind):
    """What a read of `kind` at `path` gives on the plain tables `root` (as `_D`/`_L` note it)."""
    v = _at(root, path)
    if kind == "p":
        return v is not MISSING
    if v is MISSING:
        return MISSING
    if kind == "v":
        return MISSING if isinstance(v, (dict, list)) else _leaf(v)
    if kind == "t":
        return "d" if isinstance(v, dict) else "l" if isinstance(v, list) else MISSING
    if kind == "k":
        return tuple(v.keys()) if isinstance(v, dict) else MISSING
    if kind == "n":
        return len(v) if isinstance(v, (dict, list)) else MISSING
    return _digest(v)


def _replay(root, writes):
    """A stage's writes into the tables (`_write`), in order, on `root` (plain tables, or the build's view with
    nothing recorded)."""
    global _CUR
    cur, _CUR = _CUR, None
    try:
        for op, path, b in writes:
            args = pickle.loads(b)
            node = root
            for k in path:
                node = node[k]
            if op == "set":
                node[args[0]] = args[1]
            elif op == "del":
                del node[args[0]]
            elif op == "append":
                node.append(args[0])
            elif isinstance(node, dict):        # replace
                dict.clear(node) if type(node) is _D else node.clear()
                if type(node) is _D:
                    dict.update(node, {k: _wrap(v, node._p + (k,)) for k, v in args[0].items()})
                else:
                    node.update(args[0])
            else:
                if type(node) is _L:
                    list.__setitem__(node, slice(None), [_wrap(v, ()) for v in args[0]])
                    _repath(node, node._p)
                else:
                    node[:] = args[0]
    finally:
        _CUR = cur


def _show(path):
    return ".".join(str(k) if type(k) is not int else f"[{k}]" for k in path) or "(mk.toml)"


# ------------------------------------------------------------------------------------------------- the trace
class Trace:
    """What one stage read (module docstring)."""

    def __init__(self):
        self.tables = {}          # (path, kind) -> what was read
        self.dtables = {}         # (path, kind) -> what was read inside `derived` (the cut's plan), as `tables`
        self.taken = set()        # the names of what it took through `derived` (mkmmd.core.buildstamp.DERIVED)
        self.writes = []          # (op, path, pickled args) into the tables, in order
        self.paths = set()        # files opened for reading or stat'ed
        self.dirs = set()         # folders listed
        self.code = set()         # Python files whose code ran
        self.wrote = set()        # files written (opened for writing, renamed to)
        self.stamps = {}          # sealed: path -> stamp (`_stamp`)
        self.listings = {}        # sealed: folder -> its names' digest

    def state(self):
        return {"tables": self.tables, "dtables": self.dtables, "taken": self.taken, "writes": self.writes,
                "stamps": self.stamps, "listings": self.listings}

    @classmethod
    def of(cls, d):
        t = cls()
        t.tables, t.writes, t.stamps, t.listings = d["tables"], d["writes"], d["stamps"], d["listings"]
        t.dtables, t.taken = d.get("dtables", {}), d.get("taken", set())
        return t


class _Derived:
    """What the build takes through `mkmmd.blender.build.reads.derived(name)` (the cut's plan, `Ctx.cut_plan`; the
    native bake's points) is read into the stage's `dtables`, not its `tables`: both are the stage's reads for the
    rule, and the short paths (mkmmd.native.shortpath) tell a table a stage read from one it took only through what
    mkmmd.core.buildstamp.DERIVED makes again from today's tables (`Build.record`'s `by`). Put in place of
    `reads._tables` while a build is traced (natively nothing else uses it)."""
    stage = ""

    @contextlib.contextmanager
    def taking(self, name):
        global _CUR
        t = _CUR
        if t is None:
            yield
            return
        sub = _CUR = Trace()
        try:
            yield
        finally:
            _CUR = t
            for k, v in sub.tables.items():
                t.dtables.setdefault(k, v)
            for k, v in sub.dtables.items():
                t.dtables.setdefault(k, v)
            t.writes += sub.writes
            t.paths |= sub.paths
            t.dirs |= sub.dirs
            t.code |= sub.code
            t.wrote |= sub.wrote
            t.taken |= sub.taken | {name}


_DERIVED = _Derived()


class behalf:
    """What a short path makes in place of a stage it keeps (mkmmd.native.shortpath: the cameras' rows of the bake,
    the clip keys the look path puts on after the save), as `with behalf():`: what it writes is the build's
    (`Build.written`: the kept traces' stamps of it are taken as the path leaves it, `Build.short_finish`), what it
    reads is no read of the stage running now (the kept stage's trace, a whole build's, stands for it). A class, not
    a generator: no code of contextlib's runs in the stage."""

    def __enter__(self):
        global _CUR
        self.cur, _CUR = _CUR, (Trace() if _ACTIVE is not None else _CUR)
        return self

    def __exit__(self, *exc):
        global _CUR
        _CUR = self.cur
        if _MON and _ACTIVE is not None:
            sys.monitoring.restart_events()   # the code it ran is noted again in the stage that goes on
        return False


_WRITE = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_HOOKED = []
_stat0, _lstat0 = os.stat, os.lstat


def _path(p):
    if isinstance(p, int) or p is None:
        return None
    try:
        return os.path.abspath(os.fsdecode(p))
    except (TypeError, ValueError):
        return None


def _hook(event, args):
    b = _ACTIVE
    if b is None:
        return
    t = _CUR
    if t is None:
        return
    try:
        if event == "open":
            p = _path(args[0])
            if p is None:
                return
            if (args[2] or 0) & _WRITE:
                t.wrote.add(p)
                b.written.setdefault(p, t)
            else:
                t.paths.add(p)
        elif event == "os.listdir" or event == "os.scandir":
            p = _path("." if args[0] is None else args[0])
            if p is not None:
                t.dirs.add(p)
        elif event == "os.rename":
            p = _path(args[1])
            if p is not None:
                t.wrote.add(p)
                b.written.setdefault(p, t)
        elif event == "subprocess.Popen":
            exe, argv, cwd = args[0], args[1], args[2]
            if isinstance(argv, (str, bytes)):
                argv = [argv]
            argv = list(argv or ())
            prog = exe if exe is not None else (argv[0] if argv else None)
            if prog is not None:
                prog = os.fsdecode(prog)
                found = os.path.abspath(prog) if os.sep in prog else _which(prog, args[3])
                if found:
                    t.code.add(found)
            for a in argv[1:]:
                if isinstance(a, (str, bytes, os.PathLike)):
                    a = os.fsdecode(a)
                    if a.startswith("-") or len(a) > 4096:
                        continue
                    p = os.path.abspath(os.path.join(os.fsdecode(cwd), a) if cwd else a)
                    if _isfile0(p):
                        t.paths.add(p)
        elif event == "ctypes.dlopen":
            p = _path(args[0])
            if p is not None and _isfile0(p):
                t.code.add(p)
    except Exception:  # noqa: BLE001 - a hook never breaks what it watches
        pass


def _stat_traced(path, *a, **kw):
    try:
        return _stat0(path, *a, **kw)
    finally:
        if _CUR is not None and _ACTIVE is not None and kw.get("dir_fd") is None:
            p = _path(path)
            if p is not None:
                _CUR.paths.add(p)


def _lstat_traced(path, *a, **kw):
    try:
        return _lstat0(path, *a, **kw)
    finally:
        if _CUR is not None and _ACTIVE is not None and kw.get("dir_fd") is None:
            p = _path(path)
            if p is not None:
                _CUR.paths.add(p)


def _isfile0(p):
    try:
        import stat
        return stat.S_ISREG(_stat0(p).st_mode)
    except (OSError, ValueError):
        return False


def _which(prog, env):
    """The executable `prog` resolves to on PATH (the child's environment's when it has one), or None."""
    environ = env if hasattr(env, "get") else os.environ
    path = environ.get("PATH") or os.defpath
    for d in path.split(os.pathsep):
        p = os.path.join(d or ".", prog)
        if _isfile0(p) and os.access(p, os.X_OK):
            return os.path.abspath(p)
    return None


def _stamp(p):
    """("f", size, mtime_ns) of a file, ("d",) of a folder, None of nothing there."""
    try:
        st = _stat0(p)
    except (OSError, ValueError):
        return None
    if os.path.isdir(p):
        return ("d",)
    return ("f", st.st_size, st.st_mtime_ns)


def _names(d):
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return None
    return hashlib.sha1("\n".join(names).encode("utf-8", "surrogateescape")).hexdigest()


def _under(p, roots):
    return any(p == r or p.startswith(r + os.sep) for r in roots)


# ------------------------------------------------------------------------------------------------- code
_MON = []                         # [tool id] while sys.monitoring notes code


def _code_start(code, offset):
    t = _CUR
    if t is not None:
        t.code.add(code.co_filename)
    return sys.monitoring.DISABLE


def _monitor_on():
    if _MON or not hasattr(sys, "monitoring"):
        return
    M = sys.monitoring
    for tid in (4, 3, 1):
        if M.get_tool(tid) is None:
            M.use_tool_id(tid, "mk native stamps")
            M.register_callback(tid, M.events.PY_START, _code_start)
            M.set_events(tid, M.events.PY_START)
            _MON.append(tid)
            return


def _monitor_off():
    if _MON:
        M = sys.monitoring
        tid = _MON.pop()
        M.set_events(tid, 0)
        M.register_callback(tid, M.events.PY_START, None)
        M.free_tool_id(tid)


# ------------------------------------------------------------------------------------------------- the stamp
def path(cache, out):
    """The folder of the native stamp of the build that saves `out`: `<cache>/build/<hash of out>.native/`."""
    return os.path.join(cache, FOLDER, hashlib.sha256(os.path.abspath(out).encode("utf-8")).hexdigest()[:16]
                        + ".native")


def _global(job):
    """{part: digest} of what the build is given but its tables (`_global` in the module docstring)."""
    project = {k: v for k, v in (job.get("project") or {}).items() if k != "data"}
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MK_") and k not in QUIET_ENV}

    def dg(x):
        return hashlib.sha1(repr(x).encode("utf-8", "surrogateescape")).hexdigest()
    return {"version": VERSION, "project": dg(sorted(project.items())), "args": dg(sorted(job["args"].items())),
            "config": dg(sorted((job.get("config") or {}).items())), "env": dg(env),
            "python": dg([sys.executable, sys.version])}


def _cpu():
    import resource
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + c.ru_utime + c.ru_stime


def on():
    """Whether native builds keep and use stamps: the user config's `native_stamps` (off by default), SWITCH over it."""
    from .. import config as CFG
    return CFG.load()["native_stamps"]


def start(job, project=None, force=False):
    """The build's stamp: a `Build` when stamps are on, else `Off` (the build as before: every stage, nothing kept)."""
    return Build(job, project, force=force) if on() else Off()


def explain(project_dir, **args):
    """What `mk build --native` would run now in `project_dir` (its default out and cache; `args`: the job's args
    besides): {first: the first stage to run or None, why, from: the kept stage it would start after}. Touches
    nothing."""
    from . import build as NB
    from ..blender.build import STAGES
    from ..project import Project
    proj = Project.load(project_dir)
    cache = str(proj.mk_dir / "cache")
    job = {"project": proj.to_job(), "config": NB.config(),
           "args": dict({"stages": list(STAGES), "out": str(proj.blend), "cache": cache}, **args)}
    b = Build(job, proj, dry=True)
    return {"first": None if b.first is None else b.stages[b.first], "why": b.why,
            "from": None if b.base is None else b.stages[b.base]}


class Off:
    """Stamps off: every stage runs, nothing is traced, kept or written."""
    unchanged = False
    short = None

    def note(self, ctx):
        pass

    def scene(self):
        return None

    def restore(self, ctx):
        pass

    def to_run(self, stages):
        return list(stages)

    def before(self, ctx, st):
        pass

    def after(self, ctx, st, rep):
        pass

    def failed(self, st):
        pass

    def close(self):
        pass

    def finish(self, res):
        return res


def verify(root, out, cache, rig_bin, res=None):
    """`mk build --native --verify-stamps`: a whole build of the same project (every stage, stamps off) into a scratch
    out in the stamp's folder, compared with what the stamped build left at `out`: the scene file by `mkr-rig diff
    --tol 0` (a value that differs only by the scratch folder in a path is the same), the bake by `bakediff --tol 0`,
    the files beside it (`.wear`, `.cloth`) byte for byte. {same, whole, scene, bake, files, seconds}; the scratch
    removed when the same, else kept (`folder`)."""
    import json
    import re
    from . import build as NB
    t0 = time.time()
    out = os.path.abspath(out)
    folder = os.path.join(path(cache, out), "verify")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    scratch = os.path.join(folder, os.path.basename(out))
    p = subprocess.run([sys.executable, "-c", "import sys; from mkmmd.cli.main import main; sys.exit(main())",
                        "build", "--native", "--out", scratch], cwd=root, env=dict(os.environ, **{SWITCH: "0"}),
                       capture_output=True, text=True)
    got = {"same": False, "whole": {"exit": p.returncode}}
    if p.returncode != 0:
        got["whole"]["error"] = p.stderr.strip().splitlines()[-1:]
        got["folder"] = folder
        return got
    sa, sb = os.path.splitext(out)[0], os.path.splitext(scratch)[0]
    js = os.path.join(folder, "diff.json")
    q = subprocess.run([str(rig_bin), "diff", NB.scene_path(out), NB.scene_path(scratch), "--tol", "0", "--json", js],
                       capture_output=True, text=True)
    try:
        with open(js, encoding="utf-8") as fh:
            diffs = json.load(fh)["diffs"]
    except (OSError, ValueError, KeyError):
        diffs = None

    def folder_only(d):                       # a path to a file beside the out: its bytes are compared below
        line = d.get("line") or ""
        m = re.search(r"'([^']*)' against '([^']*)", line)
        return m is not None and m.group(1).startswith(sa + ".") and m.group(2).startswith(folder) \
            and d.get("path", "").rsplit("/", 1)[-1] in ("file", "props.filepath")
    left = None if diffs is None else [d for d in diffs if not folder_only(d)]
    got["scene"] = {"exit": q.returncode, "differences": None if left is None else len(left),
                    "first": [d.get("line") for d in left[:5]] if left else q.stdout.strip().splitlines()[-2:]}
    r = subprocess.run([sys.executable, "-m", "mkmmd.bakediff", "--tol", "0", NB.bake_path(out), NB.bake_path(scratch)],
                       capture_output=True, text=True)
    got["bake"] = {"exit": r.returncode, "last": r.stdout.strip().splitlines()[-1:]}
    files = []
    for ext in (".wear", ".cloth"):
        for d, _, names in os.walk(sa + ext):
            for n in names:
                fa = os.path.join(d, n)
                fb = sb + ext + fa[len(sa + ext):]
                with open(fa, "rb") as x:
                    same = os.path.isfile(fb) and x.read() == open(fb, "rb").read()
                if not same:
                    files.append(fa)
    got["files"] = files
    checked = ((res or {}).get("stamps") or {}).get("restore_check") or {}
    got["restored"] = {st: d for st, d in checked.items() if d}     # restore_check: a keep that does not hold all
    got["same"] = left == [] and r.returncode == 0 and not files and not got["restored"]
    got["seconds"] = round(time.time() - t0, 1)
    if got["same"]:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        got["folder"] = folder
    return got


class Build:
    """A native build's stamp: made by mkmmd.native.build.build before anything else. `unchanged`: nothing the last
    build read changed (`result()` is its report); else `first` (the index in `stages` of the first stage to run),
    `why`, and `base` (the kept stage it starts after, or None: from START)."""

    def __init__(self, job, project=None, force=False, dry=False):
        from ..blender.build import STAGES
        c0, self._wall = _cpu(), time.time()
        args = job["args"]
        root = (job.get("project") or {}).get("root") or os.getcwd()
        self.cache = args.get("cache") or os.path.join(root, ".mk", "cache")
        out = args.get("out") or os.path.join(root, "build", "out.blend")
        self.out = out if os.path.isabs(out) else os.path.join(root, out)
        self.dir = path(self.cache, self.out)
        stem = os.path.splitext(self.out)[0]
        self.made_roots = [stem + s for s in SIDECARS]
        self.roots = [self.dir, self.out, *SYSTEM, os.path.realpath(tempfile.gettempdir())]
        self.stem = stem + "."                # everything the build writes beside its out: `<stem>.*`
        asked = list(args.get("stages") or STAGES)
        self.stages = [s for s in STAGES if s in asked]
        self.key = _global(job)
        self.force = force
        self.old = None if force else _load(self.dir)
        self.traces = {}          # stage -> Trace of this build (SETUP: before the first stage)
        self.written = {}         # path -> the Trace that wrote it first
        self.keeps = {}           # stage -> {folder, cpu, bytes}
        self.checked = {}         # stage -> restore_check's differences (MK_NATIVE_KEEP=check)
        self.job = job
        self.ran = {}
        self.times = {}
        data = (job.get("project") or {}).get("data")
        self.data0 = data if isinstance(data, dict) else {}       # mk.toml's tables as given (the stages' writes not in)
        self.project0 = dict(job.get("project") or {}, data=self.data0)
        self.first, self.why = self._first(self.data0)
        self.unchanged = self.first is None
        self.base = None
        if not self.unchanged and self.old is not None and self.first > 0:
            kept = [i for i, s in enumerate(self.stages[:self.first]) if s in self.old["keeps"]
                    and os.path.isdir(self.old["keeps"][s]["folder"])]
            self.base = kept[-1] if kept else None
        self.short = self.short_why = None
        self._short_part = None
        if not self.unchanged:
            self.short = self._short()
        self.times["check"] = round(_cpu() - c0, 2)
        if self.unchanged or dry or self.short:  # dry: the decision only (`explain`); short: `shortpath` builds
            return
        self.go(project)

    def go(self, project=None, why=None):
        """The stages as the rule says, traced from here on (a short path that could not be taken: `why`)."""
        if why is not None:
            self.short, self.short_why = None, why
        if self.data0 is (self.job.get("project") or {}).get("data"):   # the tables traced (the context's: SETUP)
            view = wrap(self.data0)
            self.job["project"]["data"] = view
            if project is not None:
                project.data = view
        self._since = _cpu()
        self._last_keep = 0.0
        self._trim()
        self._start()

    def _short(self):
        """A short path for what changed (mkmmd.native.shortpath): ("cameras", camera_change's) or ("looks",
        look_change's) when mkmmd.core.buildstamp's rule takes it, every other read of every stage as it was (`_first`
        with the changed tables' reads left to the rule); else None, `short_why` saying why (each rule's failed
        condition, or the read that was not as it was)."""
        from ..core import buildstamp as BS
        if self.old is None or os.environ.get(FROM):
            self.short_why = self.why
            return None
        rec = self.old.get("short")
        if not rec:
            self.short_why = "the last build kept no record for them (a build without shots or save, or one that failed)"
            return None
        why, read = [], []
        got = BS.camera_change(rec, self.project0, lambda: self._held(("shot",), read), why)
        if got is not None:
            return "cameras", got
        changed = tuple(BS.changed_tables(rec, self.data0) or ())
        got = BS.look_change(rec, self.project0, lambda: self._held(changed, read), why)
        if got is not None:
            return "looks", got
        read = iter(read)
        self.short_why = "; ".join(f"{kind}: {w}" + (f" ({next(read, '')})" if w == "a read is not as it was" else "")
                                   for kind, w in zip(("cameras", "looks"), why))
        return None

    def _held(self, skip, read):
        """Whether every read of every stage but those of the tables `skip` is as it was; else the one that is not
        added to the list `read`."""
        i, why = self._first(self.data0, skip)
        if i is None:
            return True
        own = why.startswith(("mk.toml ", "file ", "folder ", "made file ", "not built ", "failed "))   # a stage's read
        read.append(f"{self.stages[i]}: {why}" if own else why)   # (else the job, the stages or what they all read)
        return False

    def _trim(self):
        """The last stamp as far as this build keeps it (the stages up to `base`), written now: a build that stops
        half way leaves no stamp vouching for what it was replacing."""
        old = self.old
        if old is None or self.base is None:
            try:
                os.unlink(os.path.join(self.dir, "stamp.pkl"))
            except FileNotFoundError:
                pass
            return
        keep = set(self.stages[:self.base + 1])
        for s, k in list(old["keeps"].items()):
            if s not in keep:
                shutil.rmtree(k["folder"], ignore_errors=True)
                del old["keeps"][s]
        _dump(self.dir, dict(old, traces={s: t for s, t in old["traces"].items() if s in keep or s == SETUP},
                             made={}, failed=None))

    # --------------------------------------------------------------------------------------- the check
    def _first(self, data, skip=()):
        """(index of the first stage to run, why) against the last build's stamp; (None, None) when none runs.
        `skip`: top-level tables whose reads are not compared (a short path's: its own rule judges them)."""
        old = self.old
        if self.force:
            return 0, "--force"
        if old is None:
            return 0, "no stamp"
        if old["key"] != self.key:
            part = next(k for k in self.key if old["key"].get(k) != self.key[k])
            return 0, f"the job's {part} changed"
        if old["stages"] != self.stages:
            return 0, "other stages"
        why = self._changed(old["traces"][SETUP], data, skip)
        if why:
            return 0, f"before the stages: {why}"
        copied = False
        made = self._made_changed()
        forced = os.environ.get(FROM)
        for i, st in enumerate(self.stages):
            if st == forced:
                return i, f"{FROM}={st}"
            tr = old["traces"].get(st)
            if tr is None:
                return i, "not built last time" if st not in (old.get("failed") or "") else "failed last time"
            why = self._changed(tr, data, skip)
            if why:
                return i, why
            if st in made:
                return i, f"made file changed: {made[st]}"
            if tr.writes:
                if not copied:
                    import copy
                    data, copied = copy.deepcopy(data), True
                _replay(data, tr.writes)
        if self._dirty:
            self._save_old()
        return None, None

    def _changed(self, tr, data, skip=()):
        """What changed of what trace `tr` read (a line), or None; the reads of the top-level tables `skip` are not
        compared."""
        for reads in (tr.tables, tr.dtables):
            for (p, kind), v in reads.items():
                if p and p[0] in skip:
                    continue
                if _now(data, p, kind) != v:
                    return f"mk.toml {_show(p)} ({kind})"
        for p, was in tr.stamps.items():
            now = _stamp(p)
            if was is None or now is None or was[0] != "f" or now[0] != "f":
                if (was is None) == (now is None) and (was is None or was[0] == now[0]):
                    continue
                return f"file {p}"
            if now[1:3] == tuple(was[1:3]):
                continue
            if now[1] == was[1] and len(was) > 3 and was[3] is not None:
                from .. import cache as CA
                if CA.fingerprint(p) == was[3]:
                    tr.stamps[p] = (*now, was[3])      # moved, the same content: kept with its new mtime
                    self._dirty = True
                    continue
            return f"file {p}"
        for d, was in tr.listings.items():
            if _names(d) != was:
                return f"folder {d}"
        return None

    _dirty = False

    def _made_changed(self):
        """{stage: a made file that changed}: the earliest stage that wrote under its folder."""
        old = self.old
        now = _made(self.made_roots)
        out = {}
        for p in sorted(set(now) | set(old["made"])):
            if now.get(p) != old["made"].get(p):
                root = next((r for r in self.made_roots if _under(p, [r])), None)
                st = (old["writers"].get(root) or [self.stages[0]])[0]
                out.setdefault(st, p)
        return out

    def _save_old(self):
        _dump(self.dir, self.old)

    # --------------------------------------------------------------------------------------- tracing
    def _start(self):
        global _ACTIVE, _CUR
        if not _HOOKED:
            sys.addaudithook(_hook)
            _HOOKED.append(True)
        os.stat, os.lstat = _stat_traced, _lstat_traced
        _ACTIVE = self
        _monitor_on()
        from ..blender.build import reads as RD
        if not RD._tables:                    # the cut's plan read as taken (`_Derived`); natively nothing else uses it
            RD._tables.append(_DERIVED)
        self.traces[SETUP] = _CUR = Trace()

    def close(self):
        """Nothing noted any more (a build that stopped on an error: no stamp written)."""
        self._stop()

    def _stop(self):
        global _ACTIVE, _CUR
        _CUR = None
        _ACTIVE = None
        os.stat, os.lstat = _stat0, _lstat0
        _monitor_off()
        from ..blender.build import reads as RD
        if RD._tables and RD._tables[0] is _DERIVED:
            RD._tables.clear()

    def before(self, ctx, st):
        """Stage `st` starts: its reads are noted from here."""
        global _CUR
        if _CUR is not None and _CUR is self.traces.get(SETUP):
            setup, _CUR = _CUR, None
            self._seal(setup)
        self.traces[st] = _CUR = Trace()
        if _MON:
            sys.monitoring.restart_events()

    def after(self, ctx, st, rep):
        """Stage `st` ended with report `rep`: its trace sealed, its result kept when it is worth it."""
        global _CUR
        tr, _CUR = _CUR, None
        self._seal(tr)
        self.ran[st] = rep
        spent = _cpu() - self._since
        if st != self.stages[-1] and (st == "save" or st not in NOT_KEPT and (
                "all" in os.environ.get(KEEP_ALL, "") or spent >= max(KEEP_FLOOR, KEEP_RATIO * self._last_keep))):
            c0 = _cpu()
            got = self._keep(ctx, st)
            if got is not None:
                self._last_keep = got["cpu"] = round(_cpu() - c0, 2)
                self.keeps[st] = got
                if "check" in os.environ.get(KEEP_ALL, ""):
                    c0 = _cpu()
                    self.checked[st] = restore_check(self.job, ctx, got["folder"])
                    self.times["restore_check"] = round(self.times.get("restore_check", 0) + _cpu() - c0, 2)
                self._since = _cpu()

    def failed(self, st):
        global _CUR
        _CUR = None
        self.traces.pop(st, None)

    def _seal(self, tr):
        """The stamps of what `tr` read, as they are when its stage ends."""
        roots = self.roots
        for p in tr.paths:
            if p not in tr.stamps and not _under(p, roots) and not p.startswith(self.stem) \
                    and not p.endswith(".pyc"):     # byte code: its source is the code traced
                tr.stamps[p] = _stamp(p)
        for p in tr.code:
            if p and p[0] != "<" and p not in tr.stamps:
                tr.stamps[p] = _stamp(p)
        tr.paths, tr.code = set(), set()

    # --------------------------------------------------------------------------------------- keep and restore
    def _keep(self, ctx, st):
        """Stage `st`'s result into `<stamp>/keep/<NN>_<st>/` (module docstring): {folder, bytes}, or None (the
        context holds something that does not pickle: named in the report)."""
        from . import build as NB
        from ..blender.build import STAGES
        folder = os.path.join(self.dir, "keep", f"{STAGES.index(st):02d}_{st}")
        tmp = folder + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        sc = ctx.sc
        try:
            global _KEEP
            _KEEP = True
            try:
                kept, left = NB.state_out(ctx, os.path.join(tmp, "state.pkl"))
            finally:
                _KEEP = False
            if left:
                self.times.setdefault("not_kept", {})[st] = left
                shutil.rmtree(tmp, ignore_errors=True)
                return None
            if st == "save":
                subprocess.run(["cp", "-a", "--reflink=auto", NB.scene_path(ctx.path(ctx.out)),
                                os.path.join(tmp, "scene")], check=True)
            else:
                sc.save(os.path.join(tmp, "scene"))
            with open(os.path.join(tmp, "extra.pkl"), "wb") as fh:
                pickle.dump({"scene": _scene_extras(sc), "log": list(ctx.log_lines)}, fh, 4)
        except Exception as e:  # noqa: BLE001 - a result that cannot be kept: the next build runs the stage
            self.times.setdefault("not_kept", {})[st] = f"{type(e).__name__}: {e}"
            shutil.rmtree(tmp, ignore_errors=True)
            return None
        shutil.rmtree(folder, ignore_errors=True)
        os.rename(tmp, folder)
        size = sum(os.path.getsize(os.path.join(r, n)) for r, _, ns in os.walk(folder) for n in ns)
        return {"folder": folder, "bytes": size}

    def scene(self):
        """The native scene to start from: the kept scene file of `base` (None: START)."""
        if self.base is None:
            return None
        from .scn_native import Scene
        from . import build as NB
        c0 = _cpu()
        st = self.stages[self.base]
        folder = self.old["keeps"][st]["folder"]
        if st == "save":                      # the bake reads the scene file the save wrote: as it was then
            out = NB.scene_path(self.out)
            shutil.rmtree(out, ignore_errors=True)
            subprocess.run(["cp", "-a", "--reflink=auto", os.path.join(folder, "scene"), out], check=True)
        sc = Scene.read(os.path.join(folder, "scene"))
        if st == "save":                      # that copy is the file read: a save there appends what changed
            sc.m.written_at(out)
        self.times["read"] = round(_cpu() - c0, 2)
        return sc

    def restore(self, ctx):
        """The stages up to `base` restored on `ctx` (its scene read by `scene`): the kept state, the tables' writes
        of every stage restored, the log."""
        if self.base is None:
            return
        from . import build as NB
        global _CUR
        cur, _CUR = _CUR, None
        c0 = _cpu()
        try:
            st = self.stages[self.base]
            folder = self.old["keeps"][st]["folder"]
            for s in self.stages[:self.base + 1]:  # the tables as the restored stages left them, then their state
                _replay(ctx.data, self.old["traces"][s].writes)
            global _KEEP
            _KEEP = True
            try:
                NB.state_in(ctx, os.path.join(folder, "state.pkl"))
            finally:
                _KEEP = False
            with open(os.path.join(folder, "extra.pkl"), "rb") as fh:
                extra = pickle.load(fh)
            _scene_restore(ctx.sc, extra["scene"])
            ctx.log_lines[:0] = extra["log"]
        finally:
            _CUR = cur
        self.times["restore"] = round(_cpu() - c0, 2)

    def to_run(self, stages):
        """Of `stages`, those this build runs: after `base`."""
        if self.base is None:
            return list(stages)
        done = set(self.stages[:self.base + 1])
        return [s for s in stages if s not in done]

    # --------------------------------------------------------------------------------------- the end
    def result(self):
        """The last build's report, for a build in which nothing changed: as Blender's backend answers it
        (mkmmd.core.buildstamp: `unchanged` {built: the seconds it took, stamp}), with `stamps`."""
        res = dict(self.old["result"])
        res["unchanged"] = {"built": res.get("seconds"), "stamp": self.dir}
        res["stamps"] = {"stages": {s: {"ran": False} for s in self.stages}, "unchanged": True,
                         "stamp": self.dir, "built": self.old.get("at"),
                         "cpu": {"check": self.times["check"], "total": round(_cpu(), 2)}}
        res["cpu"] = {}
        return res

    def report(self, report):
        """The stages' reports: the restored stages' from the last build, then this build's."""
        out = {}
        for i, s in enumerate(self.stages):
            if self.base is not None and i <= self.base or s in self._kept:
                out[s] = self.old["result"]["stages"].get(s, {})
            elif s in report:
                out[s] = report[s]
        return out

    def finish(self, res):
        """The build's report `res` with what the stamp did (`stamps`); the new stamp written (stages that ran
        and did not fail)."""
        self._stop()
        c0 = _cpu()
        failed = (res.get("failed") or {}).get("stage")
        traces = {}
        old = self.old or {}
        last = self.stages.index(failed) if failed in self.stages else len(self.stages)
        stages = {}
        for i, s in enumerate(self.stages):
            if self.base is not None and i <= self.base or s in self._kept:
                traces[s] = old["traces"][s]
                stages[s] = {"ran": False}
            elif s in self.traces and i < last:
                traces[s] = self.traces[s]
                stages[s] = {"ran": True, "why": self.why if i == self.first else
                             f"no kept result after the change: from {self._from()}" if i < self.first else
                             f"after {self.stages[self.first]}"}
        if SETUP in self.traces:
            st = self.traces[SETUP]
            if st.paths or st.code or st.dirs:
                self._seal(st)
            for m in list(sys.modules.values()):
                f = getattr(m, "__file__", None)
                if isinstance(f, str) and f.endswith((".so", ".pyd")) and f not in st.stamps:
                    st.stamps[f] = _stamp(f)
            from . import rig
            lib = rig.library_path()
            for p in (lib, lib.parent / "mkr-rig", os.environ.get("MK_MKR_SOLVE")):
                if p:
                    st.stamps.setdefault(os.path.abspath(str(p)), _stamp(str(p)))
            traces[SETUP] = st
        elif SETUP in old.get("traces", {}):      # a short path: the stages restored, the context's reads as were
            traces[SETUP] = old["traces"][SETUP]
        written = set(self.written)
        for s, tr in traces.items():
            if s in self.traces:
                for p in list(tr.stamps):
                    if p in written:
                        del tr.stamps[p]
                    elif tr.stamps[p] is not None and _stamp(p) is None and tr.stamps[p][0] == "f":
                        del tr.stamps[p]            # read, then gone: the build's own scratch
                tr.listings = {d: _names(d) for d in tr.dirs if not _under(d, self.roots) and not d.startswith(self.stem)}   # as the build leaves them
            elif self._retrace:                     # a short path's restored or kept stage: what the path wrote, as
                for p in tr.stamps:                 # it leaves it (`short_finish`)
                    if p in written:
                        tr.stamps[p] = _stamp(p)
        _fingerprints(traces, old.get("traces") or {})
        keeps = {s: k for s, k in (old.get("keeps") or {}).items()
                 if self.base is not None and self.stages.index(s) <= min(self.base, self._stale - 1)}
        keeps.update(self.keeps)
        writers = {}
        for r in self.made_roots:
            ws = [s for s in self.stages if s in self.traces and any(_under(p, [r]) for p in self.traces[s].wrote)]
            if self.base is not None:
                ws = [s for s in (old.get("writers") or {}).get(r, [])
                      if self.stages.index(s) <= self.base or s in self._kept] + ws
                ws.sort(key=self.stages.index)
            writers[r] = ws
        res["stages"] = self.report(res.get("stages") or {})
        doc = {"version": VERSION, "key": self.key, "stages": self.stages, "traces": traces, "keeps": keeps,
               "made": _made(self.made_roots), "writers": writers, "failed": failed,
               "at": time.strftime("%Y-%m-%d %H:%M:%S"), "result": None,
               "short": None if failed else self._record(traces)}
        self.times["record"] = round(_cpu() - c0, 2)
        res["stamps"] = {"stages": stages, "from": self._from(), "why": self.why, "stamp": self.dir,
                         "keeps": {s: {"cpu": k.get("cpu"), "mb": round(k["bytes"] / 1e6, 1)}
                                   for s, k in self.keeps.items()},
                         "cpu": dict(self.times, total=round(_cpu(), 2)),
                         "wall": round(time.time() - self._wall, 1)}
        if self.short_why:
            res["stamps"]["short"] = {"taken": False, "why": self.short_why}
        if self.checked:
            res["stamps"]["restore_check"] = self.checked
        doc["result"] = {k: v for k, v in res.items() if k != "stamps"}
        doc["result"].setdefault("seconds", round(time.time() - self._wall, 1))
        _dump(self.dir, doc)
        for s in os.listdir(os.path.join(self.dir, "keep")) if os.path.isdir(os.path.join(self.dir, "keep")) else ():
            p = os.path.join(self.dir, "keep", s)
            if p not in {k["folder"] for k in keeps.values()}:
                shutil.rmtree(p, ignore_errors=True)
        return res

    def _from(self):
        return "START" if self.base is None else f"kept {self.stages[self.base]}"

    # --------------------------------------------------------------------------------------- the short paths
    def note(self, ctx):
        """After the stages: what a short path (mkmmd.native.shortpath) needs of this build, as Blender's build keeps it
        (mkmmd.blender.build.recamera.record: what the shots stage read, into `<stamp>/shots.json`, and what reads a
        shot camera; the cast's materials as the shots stage found them). A build that restored the saved scene
        (only the bake ran) carries the last build's."""
        from ..blender.build import recamera as RC
        if "save" not in self.stages or "shots" not in self.stages:
            return
        if "save" in self.ran:
            cam = RC.record(ctx, os.path.join(self.dir, "shots.json"))
            look = {"owned": ctx.look_owned} if getattr(ctx, "look_owned", None) is not None else None
        else:
            old = (self.old or {}).get("short") or {}
            cam, look = old.get("camera"), old.get("look")
        self._short_part = {"camera": cam, "look": look}

    def _record(self, traces):
        """The record mkmmd.core.buildstamp's short-path rules read (`camera_change`, `look_change`): the top-level
        tables the stages read but through `derived` (ALL: the tables whole) with their hashes and readers, what they
        took through `derived` made again, and `note`'s."""
        if self._short_part is None:
            return None
        from ..core import buildstamp as BS
        tops, by, taken = set(), {}, set()
        for s, tr in traces.items():
            for p, _ in tr.tables:
                n = p[0] if p else BS.ALL
                tops.add(n)
                by.setdefault(n, set()).add(s)
            taken |= tr.taken
        return self._rec(self._short_part, sorted(tops), {n: sorted(v) for n, v in by.items()}, sorted(taken))

    def _rec(self, part, tops, by, taken):
        from ..core import buildstamp as BS
        values = {}
        hashes = BS.derived(self.project0, taken, values)[0]
        cam = part.get("camera")
        if cam:
            cam = dict(cam, shot=self.data0.get("shot"), cut_frames=BS._digest(BS.cut_frames(values.get("cut"))))
        return {"tables": BS.tables(self.data0, tops), "by": by, "derived": hashes, "camera": cam,
                "look": part.get("look")}

    def restore_saved(self):
        """Whether the last build kept its state after `save` (a short path's start): `base` is then that keep."""
        if "save" not in self.stages or "save" not in self.old["keeps"] \
                or not os.path.isdir(self.old["keeps"]["save"]["folder"]):
            return False
        self.base = self.stages.index("save")
        return True

    def resume(self, first, why, kept=()):
        """The stages from `stages[first]` on (a short path's clip, save and bake after it made its change) run traced
        as a build's stages, the ones before restored; `kept`: stages after it the short path made what they make by
        itself (the look path's bake.json, the cameras' rows of the bake: `behalf`), their traces kept as they were."""
        self.base, self.first, self.why, self._kept = first - 1, first, why, tuple(kept)
        self._since = _cpu()
        self._last_keep = 0.0
        self._start()

    def runs(self, st):
        """A stage the short path meant to keep runs after all (what it makes could not be made by itself): its
        trace is this build's."""
        self._kept = tuple(s for s in self._kept if s != st)

    _stale = 10 ** 9                          # the index of the first stage whose keep no longer holds (`short_finish`)
    _kept = ()                                # stages after `base` restored as they were (`resume`)
    _retrace = False                          # the restored stages' stamps of what this build wrote taken again

    def short_finish(self, res, skip):
        """`finish` for a short path that made the scene and the bake of today's tables: the reads of the tables
        `skip` (which the rule judged) take today's values in every restored stage's trace, as do their stamps of the
        files the path wrote (the restored stages' results are those of a whole build reading them as the path left
        them: the path's proof, `mk build --native --verify-stamps`), and the keeps from shots on go (their scenes
        hold what the short path made again) but the one the stages it ran made. The stamp then watches what a
        whole build's does, each read as it is now."""
        import copy
        data, copied = self.data0, False
        for st in [SETUP] + [s for i, s in enumerate(self.stages) if i <= self.base or s in self._kept]:
            tr = self.old["traces"][st]
            for reads in (tr.tables, tr.dtables):
                for p, kind in list(reads):
                    if p and p[0] in skip:
                        reads[(p, kind)] = _now(data, p, kind)
            if tr.writes:
                if not copied:
                    data, copied = copy.deepcopy(data), True
                _replay(data, tr.writes)
        self.traces.pop(SETUP, None)
        self._stale = self.stages.index("shots")
        self._retrace = True
        return self.finish(res)


def _fingerprints(traces, old):
    """Each file stamp of `traces` with its content's fingerprint (the last stamp's when size and mtime are the
    same)."""
    from .. import cache as CA
    known = {}
    for tr in old.values():
        for p, s in tr.stamps.items():
            if s is not None and len(s) > 3:
                known[(p, s[1], s[2])] = s[3]
    seen = {}
    for tr in traces.values():
        for p, s in list(tr.stamps.items()):
            if s is None or s[0] != "f" or len(s) > 3:
                continue
            fp = known.get((p, s[1], s[2]))
            if fp is None:
                fp = seen.get(p)
                if fp is None:
                    try:
                        fp = CA.fingerprint(p)
                    except OSError:
                        fp = None
                    seen[p] = fp
            tr.stamps[p] = (*s, fp)


def _made(roots):
    """{file: [size, mtime_ns]} of every file under `roots`."""
    out = {}
    for r in roots:
        if os.path.isfile(r):
            st = _stat0(r)
            out[r] = (st.st_size, st.st_mtime_ns)
            continue
        for d, _, names in os.walk(r):
            for n in names:
                p = os.path.join(d, n)
                try:
                    st = _stat0(p)
                except OSError:
                    continue
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


def _load(folder):
    """The stamp in `folder`, or None (none, another version, unreadable)."""
    try:
        with open(os.path.join(folder, "stamp.pkl"), "rb") as fh:
            doc = pickle.load(fh)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ValueError):
        return None
    if doc.get("version") != VERSION:
        return None
    doc["traces"] = {k: Trace.of(v) for k, v in doc["traces"].items()}
    return doc


def _dump(folder, doc):
    os.makedirs(folder, exist_ok=True)
    doc = dict(doc, traces={k: v.state() for k, v in doc["traces"].items()})
    tmp = os.path.join(folder, f"stamp.pkl.{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(doc, fh, 4)
    os.replace(tmp, os.path.join(folder, "stamp.pkl"))


def forget(cache, out):
    """Remove the native stamp of `out` (and what it kept)."""
    shutil.rmtree(path(cache, out), ignore_errors=True)


# ------------------------------------------------------------------------------------------------- the scene
_EXTRAS = ("merged", "mesh_dirs", "part_origin", "principled", "_made", "_lit_parts", "_group_caps",
           "_written_keys", "_written_attrs", "_handed")


def _fc_names(m):
    """{id of an action's F-curve record: (action, data_path, index)} of the native model `m`."""
    F = m._doc["fcurves"]
    out = {}
    for a in m._doc["actions"]:
        for i in a["fcurves"]:
            r = F[i]
            out[id(r)] = (a["name"], r["data_path"], r["array_index"])
    return out


def _records(m):
    """{id of a datablock's record: (collection, name)} of the native model `m`."""
    return {id(r): (k, r["name"]) for k, v in m._doc.items() if isinstance(v, list)
            for r in v if isinstance(r, dict) and isinstance(r.get("name"), str)}


def _scene_extras(sc):
    """What the native scene `sc` holds in memory beyond its scene file (scn_native.Scene's own fields)."""
    names = _fc_names(sc.m)
    ex = {k: getattr(sc, k) for k in _EXTRAS if hasattr(sc, k)}
    ex["node_groups"] = dict(sc.node_groups._d)
    ex["_new_fc"] = [names[i] for i in sc._new_fc if i in names]
    ex["_true_flags"] = {names[i]: v for i, v in sc._true_flags.items() if i in names}
    ex["lit"] = {r["name"]: v for r, v in sc.m._lit.values()}     # the materials' hand-over (Material.lit): the
    # scene file read back does not hold it (a stage that changed a part's material, the strings' ring: the save's)
    obs = {id(r): r["name"] for r in sc.m._doc["objects"]}
    ex["_part_inputs"] = {obs[i]: v for i, v in sc._part_inputs.items() if i in obs}
    recs = _records(sc.m)
    ex["custom_ui"] = {recs[i]: v for i, v in sc.m._custom_ui.items() if i in recs}   # props' UI data (min, max...):
    # not in the scene file either (a stage that made a custom property with its range: the ribbons')
    ex["unsettled"] = dict(sc.sync.unsettled)
    return ex


def _scene_restore(sc, ex):
    by = {v: k for k, v in _fc_names(sc.m).items()}
    for k in _EXTRAS:
        if k in ex:
            setattr(sc, k, ex[k])
    sc.node_groups._d.update(ex.get("node_groups", {}))
    sc._new_fc = {by[n] for n in ex.get("_new_fc", ()) if n in by}
    sc._true_flags = {by[n]: v for n, v in ex.get("_true_flags", {}).items() if n in by}
    for name, rec in ex.get("lit", {}).items():
        sc.m.materials[name].lit = rec
    obs = {r["name"]: id(r) for r in sc.m._doc["objects"]}
    sc._part_inputs = {obs[n]: v for n, v in ex.get("_part_inputs", {}).items() if n in obs}
    sc.sync.unsettled.update(ex.get("unsettled", {}))
    F = {id(r): r for r in sc.m._doc["fcurves"]}
    for i, (d, n) in sc._true_flags.items():  # as they were in memory (the file holds null where no key shows them)
        F[i]["discrete"], F[i]["integer"] = d, n
    for a, path, index in ex.get("_true_flags", {}):   # owned, as the stage that keyed them left them: the save
        sc.m.actions[a].fcurves.find(path, index=index)._own()   # measures their flags on what it owns
    by = {v: k for k, v in _records(sc.m).items()}
    for k, v in ex.get("custom_ui", {}).items():
        sc.m._custom_ui[by[k]] = v


# ------------------------------------------------------------------------------------------------- the restore check
# What may differ between a live build and the same build restored from its keep: the run's own (its clock, CPU,
# log, part maker, project object, the tables: replayed and checked by path), and caches a stage refills on need.
CHECK_SKIP_CTX = {"t0", "cpu", "log_lines", "part_maker", "project_obj", "project", "data", "sc", "start_file",
                  "breath_probe", "breathe_start_error"}
CHECK_SKIP_SC = {"ctx", "_code_memo", "_geo_cache", "_tmp", "times", "_read_meshes", "_keyed_dumps", "sync", "m"}
SYNC_STATE = ("debts", "unsettled")   # of the scene's evaluator (scn_sync.Sync): what it owes and
                                  # could not write; the rest is its evaluation cache, rebuilt from the model on need
MODEL_STATE = ("_lit", "_custom_ui", "_data_mats")   # of the scene's model (model.Scene): what it holds beside
                                  # the scene file (its records: the restored scene saved again and diffed); the
                                  # rest are its indexes and caches
CHECK_MAX = 40


def _tokens(ctx):
    """({id: token} of the objects a restore makes anew (the context, its scene, the scene's model), {id of a scene
    record: (collection, index)}): what is the same object on both sides by its place, not its address."""
    sc = ctx.sc
    tok = {id(ctx): ("ctx",), id(sc): ("scene",)}
    recs = {}
    for k, v in sc.m._doc.items():
        if isinstance(v, list):
            for i, r in enumerate(v):
                if isinstance(r, dict):
                    recs[id(r)] = (k, r["name"]) if isinstance(r.get("name"), str) else (k, i)
    recs.update({i: ("fcurve", *n) for i, n in _fc_names(sc.m).items()})
    return tok, recs


def _slots(x):
    out = {}
    for c in type(x).__mro__:
        for s in getattr(c, "__slots__", ()):
            if s not in out and s not in ("__dict__", "__weakref__") and hasattr(x, s):
                out[s] = getattr(x, s)
    if hasattr(x, "__dict__"):
        out.update(vars(x))
    return out


def _differ(a, b, A, B, path, seen, out):
    """Every place (a path) where `a` (the live build's) and `b` (the restored one's) differ, into `out` (at most
    CHECK_MAX)."""
    import numpy as np
    import types
    from .model_objects import ID
    if len(out) >= CHECK_MAX:
        return
    ta, tb = A[0].get(id(a)), B[0].get(id(b))
    if ta is not None or tb is not None:
        if ta != tb:
            out.append(f"{path}: {ta or type(a).__name__} / {tb or type(b).__name__}")
        return
    if type(a) is not type(b):
        out.append(f"{path}: a {type(a).__name__} / a {type(b).__name__}")
        return
    if a is None or isinstance(a, (bool, int, float, complex, str, bytes)):
        if a != b and not (a != a and b != b):
            out.append(f"{path}: {repr(a)[:60]} / {repr(b)[:60]}")
        return
    if isinstance(a, ID) and type(a).KIND:
        if a.name != b.name:
            out.append(f"{path}: {a.name!r} / {b.name!r}")
        return
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
            out.append(f"{path}: an array {a.dtype}{a.shape} / {b.dtype}{b.shape}")
        return
    if isinstance(a, types.ModuleType):
        if a is not b:
            out.append(f"{path}: module {a.__name__} / {b.__name__}")
        return
    if isinstance(a, (types.FunctionType, types.BuiltinFunctionType, type)):
        if getattr(a, "__qualname__", None) != getattr(b, "__qualname__", None):
            out.append(f"{path}: {a.__qualname__} / {b.__qualname__}")
            return
        if isinstance(a, types.FunctionType):
            _differ([c.cell_contents for c in a.__closure__ or ()], [c.cell_contents for c in b.__closure__ or ()],
                    A, B, path + ".<closure>", seen, out)
            _differ(a.__defaults__, b.__defaults__, A, B, path + ".<defaults>", seen, out)
        return
    if isinstance(a, types.MethodType):
        if a.__func__ is not b.__func__:
            out.append(f"{path}: {a.__qualname__} / {b.__qualname__}")
        else:
            _differ(a.__self__, b.__self__, A, B, path + ".<self>", seen, out)
        return
    pair = (id(a), id(b))
    if pair in seen:
        return
    seen.add(pair)
    if isinstance(a, dict):
        def keyed(d, R):
            return {(R[1].get(k, k) if isinstance(k, int) and not isinstance(k, bool) else k): v for k, v in d.items()}
        ka, kb = keyed(a, A), keyed(b, B)
        if set(ka) != set(kb):
            extra = sorted(map(repr, set(ka) ^ set(kb)))[:3]
            out.append(f"{path}: keys {len(ka)} / {len(kb)}, {', '.join(x[:40] for x in extra)}")
            return
        for k in ka:
            _differ(ka[k], kb[k], A, B, f"{path}[{repr(k)[:40]}]", seen, out)
        return
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} items / {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _differ(x, y, A, B, f"{path}[{i}]", seen, out)
        return
    if isinstance(a, (set, frozenset)):
        def keyed(s, R):
            return {R[1].get(k, k) if isinstance(k, int) and not isinstance(k, bool) else k for k in s}
        if keyed(a, A) != keyed(b, B):
            out.append(f"{path}: a set of {len(a)} / {len(b)}")
        return
    va, vb = _slots(a), _slots(b)
    if not va and not vb:                     # opaque (native handles, locks): the same kind is all that is seen
        return
    for k in sorted(set(va) | set(vb)):
        if k not in va or k not in vb:
            out.append(f"{path}.{k}: {'set' if k in va else 'unset'} / {'set' if k in vb else 'unset'}")
        else:
            _differ(va[k], vb[k], A, B, f"{path}.{k}", seen, out)


def restore_check(job, ctx, folder):
    """The keep in `folder` restored into a fresh scene and context, as `Build.restore` does, compared with the live
    `ctx` and its scene, attribute by attribute (CHECK_SKIP_*: what may differ): [where they differ] (empty: the keep
    holds all of it). What it cannot see: module globals, native handles' insides (opaque), the tables (checked by
    path, replayed)."""
    from .. import scn
    from . import build as NB
    from .scn_native import Scene
    global _KEEP, _CUR
    cur, _CUR = _CUR, None
    live = ctx.sc
    try:
        sc2 = Scene.read(os.path.join(folder, "scene"))
        ctx2 = NB.new_ctx(job, sc2, live.parts_dir)
        _KEEP = True
        try:
            NB.state_in(ctx2, os.path.join(folder, "state.pkl"))
        finally:
            _KEEP = False
        with open(os.path.join(folder, "extra.pkl"), "rb") as fh:
            _scene_restore(sc2, pickle.load(fh)["scene"])
        A, B = _tokens(ctx), _tokens(ctx2)
        out, seen = [], set()
        va = {k: v for k, v in vars(ctx).items() if k not in CHECK_SKIP_CTX}
        vb = {k: v for k, v in vars(ctx2).items() if k not in CHECK_SKIP_CTX}
        _differ(va, vb, A, B, "ctx", seen, out)
        va = {k: v for k, v in _slots(live).items() if k not in CHECK_SKIP_SC}
        vb = {k: v for k, v in _slots(sc2).items() if k not in CHECK_SKIP_SC}
        va["sync"] = {k: getattr(live.sync, k) for k in SYNC_STATE}
        vb["sync"] = {k: getattr(sc2.sync, k) for k in SYNC_STATE}
        va["m"] = {k: getattr(live.m, k) for k in MODEL_STATE}
        vb["m"] = {k: getattr(sc2.m, k) for k in MODEL_STATE}
        _differ(va, vb, A, B, "scene", seen, out)
        again = os.path.join(folder, "again")             # the records: the restored scene saved as the keep was
        try:
            sc2.save(again)
            q = subprocess.run([str(NB.rig_bin()), "diff", os.path.join(folder, "scene"), again, "--tol", "0"],
                               capture_output=True, text=True)
            if q.returncode != 0:
                out.append("scene file saved again: " + " | ".join(q.stdout.strip().splitlines()[-4:]))
        finally:
            shutil.rmtree(again, ignore_errors=True)
        return out
    finally:
        scn.use(live)
        live.ctx = ctx
        _CUR = cur
