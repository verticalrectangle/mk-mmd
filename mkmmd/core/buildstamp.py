"""Whether `mk build` would make again what it made last time (docs/design.md: Building).

A build that succeeds leaves a stamp, `<cache>/build/<hash of the .blend's path>.json`: the hash of its job (`job_key`:
the project as the Blender side gets it, mk.toml resolved with its includes and looks, the stages and paths asked for,
the configuration, the Blender binary and the solvers' Python), every file it read (what its Python opened for reading,
what the scene points at on disk, the code of every module it ran: the library's, mmd_tools', the solvers'), each with
its size, mtime and content fingerprint (mkmmd.cache.fingerprint), the names in every folder it listed, and the files it
made (the .blend and every file of the .bake, .wear and .cloth folders beside it) with their size and mtime. A build with
the same job key whose files are all as they were (the same size and mtime, or else the same content) and whose made
files are untouched would make them again: `check` answers the last build's report and Blender is not started.
What is not an input: the project's cache (each entry is keyed by its own inputs), what the build itself wrote or read
and removed (its scratch), the job folders, Blender's own folder (the binary's size and mtime are in the job key),
/proc, /sys, /dev and /run."""
import hashlib
import json
import os
import time
from pathlib import Path

from .. import cache as CA

VERSION = 1
FOLDER = "build"                              # in the project's cache
SIDECARS = (".bake", ".wear", ".cloth")       # folders a build writes beside the .blend
SYSTEM = ("/proc", "/sys", "/dev", "/run")


def job_key(job):
    """The hash of a build's job (JSON-serialisable)."""
    return hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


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


def record(stamp, key, reads, out, skip, result):
    """Write the stamp of a build that just succeeded: `reads` is what its Blender saw (mkmmd.blender.build.reads:
    files read with their size and mtime then, folders listed, module files), `skip` folders whose files are no inputs
    (the cache, the job folders). A file that changed after the build read it leaves no stamp (the next build runs).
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
    doc = {"version": VERSION, "key": key, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files, "dirs": dirs,
           "made": made(out), "result": result}
    _write(stamp, doc)
    return None


def check(stamp, key, out):
    """The last build's report when a build with job `key` would make again what is there; else None. A file whose
    mtime moved but whose content is the same keeps the stamp (its new mtime is written into it)."""
    try:
        doc = json.loads(Path(stamp).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("version") != VERSION or doc.get("key") != key or made(out) != doc.get("made"):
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
    if moved:
        _write(stamp, doc)
    return doc["result"]


def _write(stamp, doc):
    stamp = Path(stamp)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_name(f"{stamp.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, stamp)
