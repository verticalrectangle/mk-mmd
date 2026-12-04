"""walkmemo: what a stage's walk over the frames read, kept by everything it read depends on (docs/build_speed.md: One
cast member changed). A walk (the sim's sampling of an armature's bones, perform's pass over a member's eyes and gaze
targets, a yarn's ends) evaluates a few objects on every frame under scope.only and reads their matrices: what it
reads is a function of the frames, of what it reads, and of the state of those objects and of everything their
evaluation hangs on (parents, constraint, modifier, driver and curve targets, followed through): the fingerprints of
mkmmd.blender.build.partial. Every build keeps each walk's readings in the project's cache under a hash of those (with
mk's code); a build of one member's change (`ctx.member`) takes a walk whose hash it finds instead of walking, so the
other members' walks cost a fingerprint each and the build's code runs as a whole build's does (every object, key and
name made as it makes them). Objects whose evaluation the fingerprints cannot be sure of (partial's `unsure`) are
always walked. Entries a build did not use are removed at its end."""
import hashlib
import os
import time

import bpy
import numpy as np

from . import partial as PT

FOLDER = "walks"
_CODE = []


def _code():
    """The hash of mk's Blender-side and core code (any change makes every entry another)."""
    if not _CODE:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        h = hashlib.sha1()
        for sub in ("blender", "core", "scn"):
            for d, dirs, files in sorted(os.walk(os.path.join(root, sub))):
                dirs.sort()
                for f in sorted(files):
                    if f.endswith(".py"):
                        h.update(f.encode())
                        with open(os.path.join(d, f), "rb") as fh:
                            h.update(fh.read())
        _CODE.append(h.hexdigest())
    return _CODE[0]


class Memo:
    """The build's walk readings (`get`, `put`); `read`: whether it takes them (a build of one member's change)."""

    def __init__(self, ctx):
        out = os.path.abspath(ctx.path(ctx.out)) if ctx.out else (bpy.data.filepath or "scene")
        self.dir = os.path.join(ctx.cache, FOLDER, hashlib.sha256(out.encode("utf-8")).hexdigest()[:16])
        self.read = bool(getattr(ctx, "member", None))
        self.used = set()
        self.stats = {"taken": 0, "walked": 0, "unsure": 0, "key_seconds": 0.0}

    def key(self, kind, objs, extra):
        """The hash of a walk of `kind` reading `objs` (with `extra`: what else it depends on: the frames, the bones
        read, the targets); None when an object it hangs on is one the fingerprints cannot be sure of."""
        t0 = time.time()
        sc = bpy.context.scene
        prints, todo = {}, {o.name for o in objs if o is not None}
        while todo:
            p, d, unsure = PT.fingerprints(sc, todo)
            if unsure:
                self.stats["unsure"] += 1
                self.stats["key_seconds"] += time.time() - t0
                return None
            prints.update(p)
            todo = {x for ds in d.values() for x in ds if x not in prints and x in bpy.data.objects}
        h = hashlib.sha1(repr((kind, extra, sorted(prints.items()), sc.frame_current, _code())).encode())
        self.stats["key_seconds"] += time.time() - t0
        return h.hexdigest()

    def get(self, key):
        if key is None or not self.read:
            return None
        path = os.path.join(self.dir, key + ".npz")
        try:
            with np.load(path, allow_pickle=False) as z:
                got = {k: z[k] for k in z.files}
        except (OSError, ValueError):
            return None
        self.used.add(key)
        self.stats["taken"] += 1
        return got

    def put(self, key, arrays):
        self.stats["walked"] += 1
        if key is None:
            return
        os.makedirs(self.dir, exist_ok=True)
        tmp = os.path.join(self.dir, f"{key}.{os.getpid()}.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, os.path.join(self.dir, key + ".npz"))
        self.used.add(key)

    def prune(self):
        """Remove the entries this build did not use (a whole build's walk reads replace the last ones)."""
        try:
            names = os.listdir(self.dir)
        except OSError:
            return
        for n in names:
            if n.endswith(".npz") and n[:-4] not in self.used:
                try:
                    os.remove(os.path.join(self.dir, n))
                except OSError:
                    pass


def of(ctx):
    """The build's Memo (made on first use); None for a breathe probe's build."""
    if getattr(ctx, "probe", None):
        return None
    m = getattr(ctx, "walk_memo", None)
    if m is None:
        m = ctx.walk_memo = Memo(ctx)
    return m
