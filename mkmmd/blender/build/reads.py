"""What a build reads, so that `mk build` can tell a build with nothing changed without running it (mkmmd.core.buildstamp,
docs/design.md: Building). Python's audit hooks note every file this process's Python opens (for reading, with its size
and mtime then, or for writing) and every folder it lists; `collect` adds the files the scene points at on disk (images,
fonts, libraries and what was appended from them, sounds, clips, caches, volumes: Blender reads those itself) and the
modules the build ran. Of mk.toml, the top-level tables the stages looked at (mkmmd.core.buildstamp.Tables) and what
the build took from tables only through a function the stamp runs again without Blender (`derived`: the cut's plan)."""
import contextlib
import os
import sys

from ... import scn
from ...core import buildstamp as BS

_WRITE = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_LIST = ("os.listdir", "os.scandir")
_read, _written, _listed = {}, set(), set()
_on = []                                  # [True] while noting (an audit hook cannot be taken off again)
_tables = []                              # the build's mk.toml tables (a BS.Tables) while noting


def derived(name):
    """A context in which what the build reads of mk.toml is not noted table by table: it takes `name` from those
    tables (mkmmd.core.buildstamp.DERIVED, which the stamp runs again on the next build's mk.toml) and that is noted."""
    return _tables[0].taking(name) if _tables else contextlib.nullcontext()


def stage(name):
    """The stage that reads mk.toml's tables from now on (each table notes the stages that read it)."""
    if _tables:
        _tables[0].stage = name


def start(project=None):
    """Note from now on what this process's Python opens and lists, and of `project` (the job's, as mkmmd.blender.runtime
    keeps it) the tables of mk.toml the build reads: its `data` becomes a mkmmd.core.buildstamp.Tables."""
    if not _on:
        sys.addaudithook(_hook)
        _on.append(True)
    _read.clear()
    _written.clear()
    _listed.clear()
    _tables.clear()
    if project is not None and isinstance(project.get("data"), dict):
        project["data"] = BS.Tables(project["data"])
        _tables.append(project["data"])


def _hook(event, args):
    if event != "open" and event not in _LIST:
        return
    try:
        path = args[0]
        if isinstance(path, int):         # a file descriptor: opened before, or a folder's for scandir
            return
        if path is None:                  # os.listdir() of the working folder
            path = "."
        p = os.path.abspath(os.fsdecode(path))
        if event != "open":
            _listed.add(p)
        elif (args[2] or 0) & _WRITE:
            _written.add(p)
        elif p not in _read:
            st = os.stat(p)
            _read[p] = [st.st_size, st.st_mtime_ns]
    except Exception:  # noqa: BLE001 - a hook must never break what it watches (a path that does not exist, ...)
        pass


def collect(code=()):
    """What the build read: {files: {path: [size, mtime_ns] when it was first read, or null for a file Blender read},
    dirs: [folders listed, but Python's own and the packages' (the import system lists those)], code: [the files of
    every module it ran outside Blender's own folder, and `code`: the solvers'], tables: [the top-level tables of
    mk.toml it looked at, or ALL], by: {table: [the stages that looked at it]}, derived: [what it took from mk.toml
    through mkmmd.core.buildstamp.DERIVED]}. The files it wrote are no inputs, nor byte code (a cache of the module
    files, which are)."""
    sc = scn.current()
    runtime = sc.runtime_dir

    def own(p):                                   # the backend's own files (Blender's folder), never an input
        return runtime is not None and os.path.realpath(p).startswith(runtime)
    files = {p: st for p, st in _read.items() if p not in _written and not p.endswith(".pyc")}
    for p in sc.files():
        if p not in files and p not in _written and os.path.isfile(p):
            files[p] = None
    mods = set(code)
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if isinstance(f, str) and os.path.isfile(f):
            mods.add(os.path.abspath(f))
    path = {os.path.abspath(p) for p in sys.path if isinstance(p, str) and p}
    dirs = [d for d in sorted(_listed) if d not in path and not os.path.isfile(os.path.join(d, "__init__.py"))]
    return {"files": {p: st for p, st in files.items() if not own(p)},
            "dirs": [d for d in dirs if not own(d)],
            "code": sorted(p for p in mods if not own(p)),
            "tables": sorted(_tables[0].read) if _tables else [BS.ALL],
            "by": {k: sorted(v) for k, v in sorted(_tables[0].by.items())} if _tables else {},
            "derived": sorted(_tables[0].taken) if _tables else []}
