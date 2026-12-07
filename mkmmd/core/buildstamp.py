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
import ast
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
    `setdefault`, `pop`, a write), present or not, and `by` the stages that looked at each (`stage`: the one running,
    "" outside the stages); a read of the whole (iteration, `keys`, `items`, `values`, `len`, `update`, a copy, a
    comparison, `repr`, JSON, pickling) notes every table (ALL). Inside `taking(name)` nothing is noted and `name` goes
    into `taken` (what the build takes through DERIVED). Python's fast paths that read a dict without its methods
    (`dict(d)`, `{**d}`, `f(**d)`) go through `keys` for a subclass with an `__iter__` of its own."""
    __slots__ = ("read", "taken", "by", "stage", "_quiet")

    def __init__(self, data):
        super().__init__(data)
        self.read, self.taken, self.by, self.stage, self._quiet = set(), set(), {}, "", 0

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
            self.by.setdefault(key, set()).add(self.stage)

    def _whole(self):
        self._note(ALL)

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
    from . import quad as QD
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
    got = {"needs": TR.needs(pl, dem), "points": points}
    dives = QD.stamp(pl)                                   # a quad insert's dive keys its host's camera
    if dives:
        got["dives"] = dives
    return got, pl


DERIVED = {"cut": cut}                        # what Ctx takes from mk.toml through these, by name (build.reads.derived)


def cut_frames(value):
    """What the build takes from the cut's plan (`cut`'s first value) but the shot cutting on each point's frame: all a
    move of a cut's time changes in it, besides the cameras (mkmmd.blender.build.bake.recamera writes those again)."""
    if not isinstance(value, dict) or "points" not in value:
        return value
    got = {"needs": value["needs"], "points": [p[:3] for p in value["points"]]}
    if value.get("dives"):
        got["dives"] = value["dives"]
    return got


def derived(project, names, values=None):
    """({name: hash} of what DERIVED's `names` give for `project`, {name: their second value}); `values` (a dict) is
    given what they give. A function that fails here gives None, which no stamp takes for the same: what Blender made
    of those tables cannot be told, so the build runs (and says what is wrong, if anything)."""
    hashes, extra = {}, {}
    for n in names:
        try:
            value, extra[n] = DERIVED[n](project)
        except Exception:  # noqa: BLE001 - the build runs and reports it
            hashes[n] = None
            continue
        hashes[n] = _digest(value)
        if values is not None:
            values[n] = value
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
    data, values = project.get("data") or {}, {}
    doc = {"version": VERSION, "key": key, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "data": _digest(data),
           "tables": tables(data, reads["tables"] if "tables" in reads else [ALL]), "by": reads.get("by"),
           "derived": derived(project, reads.get("derived") or [], values)[0], "files": files, "dirs": dirs,
           "made": made(out), "result": result, "members": members(data)}
    if reads.get("camera"):                        # what the shots stage read, for a camera made again (`cameras`)
        doc["camera"] = dict(reads["camera"], shot=data.get("shot"), cut_frames=_digest(cut_frames(values.get("cut"))))
    if reads.get("look"):                          # what the shots stage found of the cast, for a look made again
        doc["look"] = reads["look"]
    _write(stamp, doc)
    return None


def _load(stamp, key, out):
    """The stamp's document when it is of this version and job and what the build made is untouched; else None."""
    try:
        doc = json.loads(Path(stamp).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("version") != VERSION or doc.get("key") != key or made(out) != doc.get("made"):
        return None
    return doc


def _inputs(doc):
    """(whether every file and folder the build read is as it was, whether a file's mtime moved with its content the
    same: its new mtime is then written into `doc`)."""
    moved = False
    for p, (size, mtime, fp) in doc["files"].items():
        now = file_stamp(p)
        if now is None or now[0] != size:
            return False, moved
        if now[1] != mtime:
            if CA.fingerprint(p) != fp:
                return False, moved
            doc["files"][p] = [size, now[1], fp]
            moved = True
    return all(_names(d) == names for d, names in doc["dirs"].items()), moved


def check(stamp, key, out, project):
    """The last build's report when a build with job `key` of `project` (Project.to_job()) would make again what is
    there; else None. A file whose mtime moved but whose content is the same keeps the stamp (its new mtime is written
    into it). The tables the build read and what it derived from mk.toml are compared only when mk.toml is not the
    same as a whole (`data`): with every file the same, the same mk.toml derives the same."""
    doc = _load(stamp, key, out)
    if doc is None:
        return None
    data = project.get("data") or {}
    same = _digest(data) == doc["data"]
    if not same and tables(data, doc["tables"]) != doc["tables"]:
        return None
    held, moved = _inputs(doc)
    if not held:
        return None
    if not same:                                         # last: the cut's plan is the dearest to make
        hashes, extra = derived(project, doc["derived"])
        if hashes != doc["derived"] or None in hashes.values():
            return None
        doc["data"], doc["result"] = _digest(data), _report(doc["result"], extra)   # the next check needs no plan
    if moved or not same:
        _write(stamp, doc)
    return doc["result"]


def cameras(stamp, key, out, project):
    """When a build of `project` would differ from the last one only in some shots' cameras: {shots: their names,
    samples and reach: the files of what the last build's shots stage read and of where its clip search saw each
    object, result: its report (`_report`'s), doc: the stamp}, else None. The rule is `camera_change`'s, on the stamp
    whose files and folders are all as they were (`_inputs`)."""
    doc = _load(stamp, key, out)
    got = camera_change(doc, project, lambda: _inputs(doc)[0]) if doc else None
    if got is None:
        return None
    return dict(got, result=_report(doc["result"], got.pop("extra")), doc=doc)


def changed_tables(rec, data):
    """The names of the top-level tables of mk.toml's `data` whose hash is not the one a build's record `rec` keeps
    ({tables: {name: hash}, by: {name: [the stages that read it]}}); None when that build read mk.toml whole or kept
    no readers."""
    if ALL in rec["tables"] or not isinstance(rec.get("by"), dict):
        return None
    now = tables(data, rec["tables"])
    return [n for n in now if now[n] != rec["tables"][n]]


def _no(why, line):
    """A rule's refusal: None, its reason `line` added to the list `why` (when the caller keeps one)."""
    if why is not None:
        why.append(line)
    return None


def camera_change(rec, project, held, why=None):
    """THE rule of a camera change made on the saved scene, for either backend: when a build of `project` would differ
    from the build that left the record `rec` ({tables, by, derived, camera}: what it read of mk.toml, the stages that
    read each table, what it took through DERIVED, its camera readings) only in some shots' cameras: {shots: their
    names, samples, reach, extra: DERIVED's second values}, else None. That is when the tables differ only in
    `[[shot]]` entries that differ only in what makes their cameras (mkmmd.core.shotspec.CAMERA, in the shot or in an
    output's table: `camera_shots`), no stage but shots read `[[shot]]` (the text stage's lyric zones read the cut),
    everything else the build read is as it was (`held()`: the backend's own check of its files and other reads), the
    cut's plan gives the same but, maybe, which shot cuts on a point's frame (`cut_frames`), the build kept its
    readings and found nothing else that reads a camera (`camera`: mkmmd.blender.build.recamera), no stage after shots
    touched those cameras, and every target and mount they read was read on every frame. `why`: a list the condition
    that failed is added to (`held` may add its own)."""
    from . import shotspec as SP
    cam = rec.get("camera")
    if not cam:
        return _no(why, "the last build kept no record of its cameras")
    if cam.get("refused"):
        return _no(why, f"something reads a shot camera: {'; '.join(cam['refused'])}")
    data = project.get("data") or {}
    changed = changed_tables(rec, data)
    if changed is None:
        return _no(why, "the last build read mk.toml whole")
    if changed != ["shot"]:
        return _no(why, f"the tables changed are not [[shot]] alone: {', '.join(changed)}" if changed else
                   "no table changed")
    if rec["by"].get("shot") != ["shots"]:
        return _no(why, f"[[shot]] is read by {', '.join(rec['by'].get('shot') or ())}, not the shots stage alone")
    names = camera_shots(cam.get("shot"), data.get("shot"))
    if not names:
        return _no(why, "[[shot]] changed in more than its cameras")
    if not os.path.isfile(cam.get("samples") or ""):
        return _no(why, "no record of what the shots stage read")
    outs = [o["name"] for o in project.get("outputs") or []] or ["main"]
    for spec in data["shot"]:
        if spec["name"] not in names:
            continue
        for o in outs:
            sp = SP.merged(spec, (spec.get("aspect") or {}).get(o))
            if f"{spec['name']}@{o}" in cam.get("touched", ()):
                return _no(why, f"a stage after shots touched the camera of {spec['name']}@{o}")
            if sp.get("mount") and sp["mount"] not in cam["mounts"]:
                return _no(why, f"{spec['name']}@{o} mounts on {sp['mount']!r}, which the shots stage did not read")
            if any(not SP.is_point(r) and SP.ref_key(r) not in cam["points"] for r in SP.refs(sp)):
                return _no(why, f"{spec['name']}@{o} reads a target the shots stage did not read on every frame")
    if not held():
        return _no(why, "a read is not as it was")
    values = {}
    hashes, extra = derived(project, rec["derived"], values)
    bad = [n for n in hashes if hashes[n] is None or hashes[n] != rec["derived"][n] and (
        n != "cut" or _digest(cut_frames(values["cut"])) != cam.get("cut_frames"))]
    if bad:
        return _no(why, f"what the build takes from the tables changed: {', '.join(bad)}")
    return {"shots": names, "samples": cam["samples"], "reach": cam.get("reach"), "extra": extra}

MEMBER_TABLES = ("pose", "perform", "sim", "move", "motion", "folds", "cloth")   # [<table>.<cast name>]
MEMBER_LISTS = ("stepped",)                    # [[<table>]] entries, each of one `cast`


def members(data):
    """The hash of each cast member's part of the member tables of mk.toml's `data`: {table: {member: hash}} for
    MEMBER_TABLES, {table: [[cast, hash] per entry]} for MEMBER_LISTS; None for a table not of that form."""
    out = {}
    for t in MEMBER_TABLES:
        v = data.get(t)
        out[t] = {k: _digest(x) for k, x in v.items()} if isinstance(v, dict) else None if t in data else {}
    for t in MEMBER_LISTS:
        v = data.get(t)
        ok = isinstance(v, list) and all(isinstance(e, dict) and isinstance(e.get("cast"), str) for e in v)
        out[t] = [[e["cast"], _digest(e)] for e in v] if ok else None if t in data else []
    return out


def changed_members(old, new, names):
    """The cast members whose parts of the tables `names` differ between two `members` records; None when a change
    cannot be put to members (a table not of that form, an entry added to or removed from a list)."""
    who = set()
    for t in names:
        a, b = (old or {}).get(t), new.get(t)
        if a is None or b is None:
            return None
        if t in MEMBER_LISTS:
            if len(a) != len(b):
                return None
            for x, y in zip(a, b):
                if x != y:
                    who.update((x[0], y[0]))
        else:
            who.update(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return who


def member(stamp, key, out, project):
    """When a build of `project` would differ from the last one only in one cast member's parts of the member tables
    (MEMBER_TABLES, MEMBER_LISTS): {member: its name, tables: the changed ones}, else None. That is when the stamp
    holds (`check`) for everything but those tables, every change in them is that member's (`changed_members`: a
    `[pose.<m>]`, `[perform.<m>]`, `[sim.<m>]` ... table, a `[[stepped]]` entry whose `cast` is it before and after),
    it is a `[[cast]]` of the project, and the cut's plan gives the same. The stages then run whole and the bake is made
    for what that member reaches (mkmmd.blender.build.partial)."""
    doc = _load(stamp, key, out)
    if not doc or ALL in doc["tables"] or "members" not in doc:
        return None
    data = project.get("data") or {}
    now = tables(data, doc["tables"])
    changed = [n for n in now if now[n] != doc["tables"][n]]
    if not changed or any(n not in MEMBER_TABLES + MEMBER_LISTS for n in changed):
        return None
    who = changed_members(doc["members"], members(data), changed)
    casts = {c.get("name") for c in data.get("cast") or [] if isinstance(c, dict)}
    if who is None or len(who) != 1 or not who <= casts:
        return None
    held, _ = _inputs(doc)
    if not held:
        return None
    hashes, _ = derived(project, doc["derived"])
    if hashes != doc["derived"] or None in hashes.values():
        return None
    return {"member": next(iter(who)), "tables": changed}


LOOK_TABLES = ("vector", "medium", "shot")    # a look's tables, when the shots stage alone reads them (`looks`)


def looks(stamp, key, out, project):
    """When a build of `project` would differ from the last one only in looks: {tables: the changed ones, owned: what
    the last build's shots stage found of the cast's materials, result: its report (`_report`'s), doc: the stamp}, else
    None. The rule is `look_change`'s, on the stamp whose files and folders are all as they were (`_inputs`)."""
    doc = _load(stamp, key, out)
    got = look_change(doc, project, lambda: _inputs(doc)[0]) if doc else None
    if got is None:
        return None
    return dict(got, result=_report(doc["result"], got.pop("extra")), doc=doc)


def look_change(rec, project, held, why=None):
    """THE rule of a look change made on the saved scene, for either backend: when a build of `project` would differ
    from the build that left the record `rec` ({tables, by, derived, camera, look}) only in looks: {tables: the
    changed ones, owned: what its shots stage found of the cast's materials, extra: DERIVED's second values}, else
    None. That is when the tables differ only in LOOK_TABLES that only the shots stage read, of which `[[shot]]`
    entries differ only in a look's keys (mkmmd.core.shotspec.LOOK, in the shot or in an output's table), everything
    else the build read is as it was (`held()`), the cut's plan gives the same, the project does not breathe (its
    probe's palette normalises the looks too) and the build kept what its shots stage found (`look`:
    mkmmd.blender.build.relook). `why`: as `camera_change`'s."""
    from . import shotspec as SP
    if (rec.get("look") or {}).get("owned") is None:
        return _no(why, "the last build kept no record of what its shots stage found of the materials")
    data = project.get("data") or {}
    if (data.get("look") or {}).get("breathe"):
        return _no(why, "the project breathes")
    changed = changed_tables(rec, data)
    if changed is None:
        return _no(why, "the last build read mk.toml whole")
    if not changed:
        return _no(why, "no table changed")
    other = [n for n in changed if n not in LOOK_TABLES]
    if other:
        return _no(why, f"tables other than a look's changed: {', '.join(other)}")
    other = [n for n in changed if rec["by"].get(n) != ["shots"]]
    if other:
        return _no(why, f"{', '.join(other)} read by other stages than shots")
    if "shot" in changed and _only_keys(((rec.get("camera") or {}).get("shot")), data.get("shot"), SP.LOOK) is None:
        return _no(why, "[[shot]] changed in more than its looks")
    if not held():
        return _no(why, "a read is not as it was")
    hashes, extra = derived(project, rec["derived"])
    if hashes != rec["derived"]:
        return _no(why, "what the build takes from the tables changed: "
                        f"{', '.join(n for n in hashes if hashes[n] != rec['derived'].get(n))}")
    return {"tables": changed, "owned": rec["look"]["owned"], "extra": extra}



def camera_shots(old, new):
    """The names of the `[[shot]]` entries of `new` that differ from those of `old` only in what makes their cameras
    (mkmmd.core.shotspec.CAMERA, in the shot or in its `aspect` tables); None when anything else differs: an entry
    added, removed, renamed or moved, a look, a plate, a fisheye."""
    from . import shotspec as SP
    return _only_keys(old, new, SP.CAMERA)


def _only_keys(old, new, keys):
    """The names of the `[[shot]]` entries of `new` that differ from those of `old` only in `keys` (in the shot or in
    its `aspect` tables); None when anything else differs: an entry added, removed, renamed or moved, another key."""
    if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(new):
        return None
    names = []
    for a, b in zip(old, new):
        if not (isinstance(a, dict) and isinstance(b, dict)) or a.get("name") != b.get("name"):
            return None
        if a != b:
            if not _camera_only(a, b, keys):
                return None
            names.append(b["name"])
    return names


def _camera_only(a, b, keys, aspect=True):
    for k in set(a) | set(b):
        if k in keys or a.get(k) == b.get(k):
            continue
        x, y = a.get(k), b.get(k)
        if not (aspect and k == "aspect" and isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y)):
            return False
        if not all(isinstance(x[o], dict) and isinstance(y[o], dict) and _camera_only(x[o], y[o], keys, False)
                   for o in x):
            return False
    return True


_CALLS = {"screen", "cam", "scene", "obj", "getattr", "setattr", "eval", "exec", "globals", "locals", "vars", "compile",
          "__import__"}
_LEADS = {"camera", "cameras", "scene", "scenes", "view_layer", "view_layers", "object_instances", "all_objects",
          "collection", "collections", "users_collection", "children", "children_recursive", "parent", "target",
          "targets", "object", "focus_object", "instance_object", "users_scene", "window", "screen", "area", "region",
          "space_data", "active_object", "selected_objects", "objects"}


def camera_free(expr, cameras):
    """Whether an expression of mk's namespace (mkmmd.blender.ops_core._namespace: a layer's point, a ring's centre)
    surely reads no camera: it names none of `cameras`, calls neither `screen` nor `cam` nor reads `scene` (which holds
    the camera), reaches an object only as `….objects["name"]` or `obj("name")` by a name that is no camera, and goes
    from nothing to another object (a parent, a constraint's target, a collection, a scene)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    cams, named = set(cameras), set()

    def name(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in cams
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "objects" \
                and name(node.slice):
            named.add(id(node.value))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "obj" \
                and len(node.args) == 1 and not node.keywords and name(node.args[0]):
            named.add(id(node.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in cams:
            return False
        if isinstance(node, ast.Name) and node.id in _CALLS and id(node) not in named:
            return False
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _LEADS and id(node) not in named):
            return False
    return True

def named_objects(expr):
    """The names of the objects an expression of mk's namespace reads, when it reaches objects only as
    `….objects["name"]` or `obj("name")` and nothing else of the scene (`camera_free`'s test); else None."""
    if not camera_free(expr, ()):
        return None
    names = set()
    for node in ast.walk(ast.parse(expr, mode="eval")):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "objects" \
                and isinstance(node.slice, ast.Constant):
            names.add(node.slice.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "obj" and node.args \
                and isinstance(node.args[0], ast.Constant):
            names.add(node.args[0].value)
    return names



def carry(doc, reads):
    """What a build that made some cameras or the looks again on the last build's scene read (`reads`, its Blender's)
    with what that build read (its stamp `doc`, as `cameras` or `looks` found it): files, folders, code, the tables and
    their readers, what it derived, its kept readings (`camera`, `look`). For `record`."""
    by = {k: set(v) for k, v in (doc.get("by") or {}).items()}
    for k, v in (reads.get("by") or {}).items():
        by.setdefault(k, set()).update(v)
    files = {p: v[:2] for p, v in doc["files"].items()}
    files.update(reads.get("files") or {})
    return {"files": files, "dirs": sorted(set(doc["dirs"]) | set(reads.get("dirs") or [])),
            "code": reads.get("code") or [], "tables": sorted(set(doc["tables"]) | set(reads.get("tables") or [])),
            "by": {k: sorted(v) for k, v in sorted(by.items())},
            "derived": sorted(set(doc["derived"]) | set(reads.get("derived") or [])),
            "camera": {k: v for k, v in (doc.get("camera") or {}).items() if k != "shot"}, "look": doc.get("look")}


def _write(stamp, doc):
    stamp = Path(stamp)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_name(f"{stamp.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, stamp)
