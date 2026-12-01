"""Whether `mk build` would make again what it made last time (docs/design.md: Building).

A build that succeeds leaves a stamp, `<cache>/build/<hash of the .blend's path>.json`: the hash of its job (`job_key`:
the project as the Blender side gets it but its mk.toml tables, the stages and paths asked for, the configuration, the
Blender binary and the solvers' Python), the hash of each top-level table of mk.toml (with its includes and looks
resolved) the build looked at (`tables`; all of mk.toml when it read it whole), the hash of what it took from tables
through a function run again here (`DERIVED`: the cut's plan, `cut`), every file it read (what its Python opened for
reading, what the scene points at on disk, the code of every module it ran: the library's, mmd_tools', the solvers'),
each with its size, mtime and content fingerprint (mkmmd.cache.fingerprint), the names in every folder it listed, and
the files it made (the .blend and every file of the .bake, .wear and .cloth folders beside it) with their size and
mtime. A build with the same job key whose tables, derived values and files are all as they were (a file the same size
and mtime, or else the same content) and whose made files are untouched would make them again: `check` answers the last
build's report and Blender is not started. A table no stage reads (`[[fx]]`, `[post]`, a render preset) is no input.
What is not an input either: the project's cache (each entry is keyed by its own inputs), what the build itself wrote or
read and removed (its scratch), the job folders, Blender's own folder (the binary's size and mtime are in the job key),
/proc, /sys, /dev and /run."""
import contextlib
import copy
import hashlib
import json
import os
import time
from pathlib import Path

from .. import cache as CA

VERSION = 2
ALL = "*"                                     # a build that read mk.toml whole (mkmmd.blender.build.reads.Tables)
FOLDER = "build"                              # in the project's cache
SIDECARS = (".bake", ".wear", ".cloth")       # folders a build writes beside the .blend
SYSTEM = ("/proc", "/sys", "/dev", "/run")


def job_key(job):
    """The hash of a build's job (JSON-serialisable)."""
    return _digest(job)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


class Tables(dict):
    """mk.toml's tables as a build reads them (the job's project `data` in the build's Blender, `Ctx.data`:
    mkmmd.blender.build.reads): `read` holds the names of the top-level tables looked at (`get`, `[]`, `in`,
    `setdefault`, `pop`, a write), present or not; a read of the whole (iteration, `keys`, `items`, `values`, `len`,
    `update`, a copy, a comparison, `repr`, JSON, pickling) notes every table (ALL). Inside `taking(name)` nothing is
    noted and `name` goes into `taken` (what the build takes through DERIVED). Python's fast paths that read a dict
    without its methods (`dict(d)`, `{**d}`, `f(**d)`) go through `keys` for a subclass with an `__iter__` of its own."""
    __slots__ = ("read", "taken", "_quiet")

    def __init__(self, data):
        super().__init__(data)
        self.read, self.taken, self._quiet = set(), set(), 0

    @contextlib.contextmanager
    def taking(self, name):
        self.taken.add(name)
        self._quiet += 1
        try:
            yield
        finally:
            self._quiet -= 1

    def _note(self, key):
        if not self._quiet:
            self.read.add(key)

    def _whole(self):
        if not self._quiet:
            self.read.add(ALL)

    def __getitem__(self, key):
        self._note(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._note(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._note(key)
        return super().__contains__(key)

    def setdefault(self, key, default=None):
        self._note(key)
        return super().setdefault(key, default)

    def pop(self, key, *default):
        self._note(key)
        return super().pop(key, *default)

    def __setitem__(self, key, value):
        self._note(key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._note(key)
        super().__delitem__(key)

    def __iter__(self):
        self._whole()
        return super().__iter__()

    def __reversed__(self):
        self._whole()
        return super().__reversed__()

    def __len__(self):
        self._whole()
        return super().__len__()

    def keys(self):
        self._whole()
        return super().keys()

    def values(self):
        self._whole()
        return super().values()

    def items(self):
        self._whole()
        return super().items()

    def update(self, *args, **kwargs):
        self._whole()
        super().update(*args, **kwargs)

    def popitem(self):
        self._whole()
        return super().popitem()

    def clear(self):
        self._whole()
        super().clear()

    def copy(self):
        self._whole()
        return dict(super().items())

    def __eq__(self, other):
        self._whole()
        return super().__eq__(other)

    def __ne__(self, other):
        self._whole()
        return super().__ne__(other)

    __hash__ = None

    def __repr__(self):
        self._whole()
        return super().__repr__()

    def __or__(self, other):
        self._whole()
        return dict(super().items()) | other

    def __ror__(self, other):
        self._whole()
        return other | dict(super().items())

    def __ior__(self, other):
        self._whole()
        super().update(other)
        return self

    def __reduce_ex__(self, protocol):      # copy, deepcopy and pickle give a plain dict, as the plain dict before did
        self._whole()
        return dict, (dict(super().items()),)


def tables(data, names):
    """{name: hash} of the top-level tables `names` of mk.toml's `data`, each as present or not and its value (ALL:
    the whole of it)."""
    return {n: _digest(data) if n == ALL else _digest([n in data, data.get(n)]) for n in names}


def cut(project):
    """What the build takes from the cut's plan (mkmmd.core.transition.plan, as `Ctx.cut_plan` makes it) of `project`
    (Project.to_job()): ({needs: the frames each shot lends to transitions, inserts and collages, which the shots stage
    keys its camera over; points: [frame, key, expression, shot] the layers ask for, which the bake evaluates} or
    {error: the plan's}, the plan or None)."""
    from . import palette as PAL
    from . import transition as TR
    data = copy.deepcopy(project.get("data") or {})
    look = data.get("look", {})
    try:
        pl = TR.plan(data, float(project.get("fps", 30)), int(project.get("frame0", 1)),
                     PAL.get(look.get("palette", "rose-pine-moon"), look.get("slots")))
    except TR.TransitionError as e:
        return {"error": str(e)}, None
    dem = TR.demands(pl)
    points = [[f, it["key"], it["expr"], it["shot"]] for f, items in dem.items() for it in items
              if it["kind"] == "point"] if TR.has_effects(pl) else []
    return {"needs": TR.needs(pl, dem), "points": points}, pl


DERIVED = {"cut": cut}                        # what Ctx takes from mk.toml through these, by name (build.reads.derived)


def derived(project, names):
    """({name: hash} of what DERIVED's `names` give for `project`, {name: their second value}). A function that fails
    here gives None, which no stamp takes for the same: what Blender made of those tables cannot be told, so the build
    runs (and says what is wrong, if anything)."""
    hashes, extra = {}, {}
    for n in names:
        try:
            value, extra[n] = DERIVED[n](project)
        except Exception:  # noqa: BLE001 - the build runs and reports it
            hashes[n] = None
            continue
        hashes[n] = _digest(value)
    return hashes, extra


def _report(result, extra):
    """The last build's report with what it says of the cut's plan made from today's mk.toml (the shots stage's
    `_cut_effects`): those tables may have changed without a change to what the build made."""
    from . import transition as TR
    shots = (result.get("stages") or {}).get("shots") if "cut" in extra else None
    if isinstance(shots, dict):
        pl = extra["cut"]
        if pl is not None and TR.has_effects(pl):
            shots["_cut_effects"] = TR.summary(pl)
        else:
            shots.pop("_cut_effects", None)
    return result


def file_stamp(path):
    """[size, mtime_ns] of a file, or None when there is none."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns] if os.path.isfile(path) else None


def path(cache, out):
    """Where the stamp of the build that saves `out` is kept."""
    return Path(cache) / FOLDER / (hashlib.sha256(os.path.abspath(out).encode("utf-8")).hexdigest()[:16] + ".json")


def made(out):
    """{file: [size, mtime_ns]} of what a build of `out` made: the .blend and the files of the folders beside it."""
    out = os.path.abspath(out)
    files = [out]
    stem = os.path.splitext(out)[0]
    for ext in SIDECARS:
        for root, _, names in os.walk(stem + ext):
            files += [os.path.join(root, n) for n in names]
    stamps = {f: file_stamp(f) for f in sorted(files)}
    return {f: s for f, s in stamps.items() if s is not None}


def _names(folder):
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    return hashlib.sha1("\n".join(names).encode("utf-8", "surrogateescape")).hexdigest()


def _under(p, roots):
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def forget(stamp):
    """Remove a stamp (a build is about to change what it vouches for)."""
    try:
        os.unlink(stamp)
    except FileNotFoundError:
        pass


def record(stamp, key, reads, out, skip, result, project):
    """Write the stamp of a build that just succeeded: `reads` is what its Blender saw (mkmmd.blender.build.reads:
    files read with their size and mtime then, folders listed, module files, the tables of mk.toml looked at, what it
    took through DERIVED), `skip` folders whose files are no inputs (the cache, the job folders), `project` what it was
    given (Project.to_job()). A file that changed after the build read it leaves no stamp (the next build runs).
    Returns None when the stamp was written, else the file that changed."""
    out = os.path.abspath(out)
    stem = os.path.splitext(out)[0]
    roots = [os.path.abspath(p) for p in skip] + [stem + ext for ext in SIDECARS + (".bake.part",)]
    roots += [out, out + "1", *SYSTEM]                                             # .blend1: Blender's backup
    files = {}
    seen = dict(reads.get("files") or {})
    for p in reads.get("code") or []:
        seen.setdefault(p, None)
    for p, then in sorted(seen.items()):
        if _under(p, roots):
            continue
        now = file_stamp(p)
        if now is None:                            # read, then gone: the build's own scratch
            continue
        if then is not None and list(then) != now:
            forget(stamp)
            return p
        files[p] = now + [CA.fingerprint(p)]
    dirs = {}
    for d in reads.get("dirs") or []:
        if not _under(d, roots) and os.path.isdir(d):
            dirs[d] = _names(d)
    data = project.get("data") or {}
    doc = {"version": VERSION, "key": key, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "data": _digest(data),
           "tables": tables(data, reads["tables"] if "tables" in reads else [ALL]),
           "derived": derived(project, reads.get("derived") or [])[0], "files": files, "dirs": dirs, "made": made(out),
           "result": result}
    _write(stamp, doc)
    return None


def check(stamp, key, out, project):
    """The last build's report when a build with job `key` of `project` (Project.to_job()) would make again what is
    there; else None. A file whose mtime moved but whose content is the same keeps the stamp (its new mtime is written
    into it). The tables the build read and what it derived from mk.toml are compared only when mk.toml is not the
    same as a whole (`data`): with every file the same, the same mk.toml derives the same."""
    try:
        doc = json.loads(Path(stamp).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("version") != VERSION or doc.get("key") != key or made(out) != doc.get("made"):
        return None
    data = project.get("data") or {}
    same = _digest(data) == doc["data"]
    if not same and tables(data, doc["tables"]) != doc["tables"]:
        return None
    moved = False
    for p, (size, mtime, fp) in doc["files"].items():
        now = file_stamp(p)
        if now is None or now[0] != size:
            return None
        if now[1] != mtime:
            if CA.fingerprint(p) != fp:
                return None
            doc["files"][p] = [size, now[1], fp]
            moved = True
    for d, names in doc["dirs"].items():
        if _names(d) != names:
            return None
    if not same:                                         # last: the cut's plan is the dearest to make
        hashes, extra = derived(project, doc["derived"])
        if hashes != doc["derived"] or None in hashes.values():
            return None
        doc["data"], doc["result"] = _digest(data), _report(doc["result"], extra)   # the next check needs no plan
    if moved or not same:
        _write(stamp, doc)
    return doc["result"]


def _write(stamp, doc):
    stamp = Path(stamp)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_name(f"{stamp.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, stamp)
