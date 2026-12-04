"""The part maker's Blender side (`make_part`): one part made in a clean file as Blender's build makes it, written by
`part_dump.make`. Its native side, which starts this Blender once a build and feeds it, is mkmmd/native/partmaker.py.

A request (the op's args, JSON):

    {"kind", "name", "build": "package.module:function", "args": [...], "kw": {...}, "table", "files", "palette",
     "makers": [...], "out": the part's folder, "cache": the build's ctx.cache, "deps": [requests],
     "frame": the build's frame when it asked (None: the scene stage's)}

The arguments are encoded (`partmaker.encode`): `{"$sc": 1}` is the scene (Blender's backend), `{"$ctx": 1}` the
build's context, `{"$id": [bpy.data collection, name]}` a datablock (a collection is made as the stage makes it, under
the scene's; anything else must be in the file: made by a dependency), `{"$tuple": [...]}`, `{"$obj": "module:Class",
"attrs": {...}}` a plain object (a cast `Member`), lists and dicts as they are.

Each request: the file is the bridge's empty file opened again, the build's context made for the project, the scene
stage run (the clock, fps, frame range and render settings every maker sees in a build), each dependency's maker run
(a motion is made on its model's armature: the model made again, not written), then `part_dump.make` into a folder
beside `out`, which replaces `out` whole.
"""
import importlib
import os
import shutil
import time

import bpy

from . import part_dump as PD
from .runtime import CTX, op

_LOADED = time.time()                                 # when this Blender loaded mk's code (its start)


def _moved():
    """mk's modules whose source changed after this Blender loaded them: a part made now would hold the old code
    under a key hashed from the new source; the maker starts a new Blender instead."""
    import sys
    out = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("mkmmd") and f:
            try:
                if os.path.getmtime(f) > _LOADED:
                    out.append(name)
            except OSError:
                continue
    return sorted(out)


def _clean():
    from .. import bridge
    from .. import config as CFG
    path = str(bridge.empty_blend(CFG.load()))
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)


def _decode(v, ctx, soft=False):
    """A request's value in this file. `soft` (inside a plain object's attributes: a cast `Member` carries handles of
    things later stages made, such as its IK goals): a datablock the file lacks is None, and a maker that reads it
    fails on its own; elsewhere a missing datablock is an error."""
    if isinstance(v, dict):
        if len(v) == 1 and "$sc" in v:
            return ctx.sc
        if len(v) == 1 and "$ctx" in v:
            return ctx
        if "$id" in v:
            coll, name = v["$id"]
            if coll == "collections":
                return ctx.sc.make("collection", name)
            got = getattr(bpy.data, coll).get(name)
            if got is None and not soft:
                raise LookupError(f"{coll} {name!r} is not in the part's file (made by no dependency)")
            return got
        if len(v) == 1 and "$tuple" in v:
            return tuple(_decode(x, ctx, soft) for x in v["$tuple"])
        if "$obj" in v:
            mod, _, cls = v["$obj"].partition(":")
            k = getattr(importlib.import_module(mod), cls)
            o = k.__new__(k)
            o.__dict__.update({a: _decode(x, ctx, True) for a, x in v["attrs"].items()})
            return o
        return {k: _decode(x, ctx, soft) for k, x in v.items()}
    if isinstance(v, list):
        return [_decode(x, ctx, soft) for x in v]
    return v


def _build(req, ctx):
    mod, fn = PD._maker(req["build"], req["kind"])
    return getattr(mod, fn), [_decode(a, ctx) for a in req.get("args", [])], \
        {k: _decode(x, ctx) for k, x in (req.get("kw") or {}).items()}


@op("make_part")
def make_part(args):
    from .build import Ctx
    t0 = time.perf_counter()
    moved = _moved()
    if moved:
        return {"restart": moved}
    _clean()
    job = {"project": CTX["project"], "config": CTX["config"],   # `probe`: the breathe probe's palette (build.Ctx)
           "args": {"cache": args["cache"], "probe": args.get("probe")}}
    ctx = Ctx(job)
    importlib.import_module("mkmmd.blender.build.scene").run(ctx)
    if args.get("frame") is not None:                  # the build's frame when it asked for the part
        bpy.context.scene.frame_set(int(args["frame"]))
    for dep in args.get("deps") or []:
        build, a, kw = _build(dep, ctx)
        build(*a, **kw)
    t1 = time.perf_counter()
    build, a, kw = _build(args, ctx)
    out = args["out"]
    tmp = f"{out}.making.{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    request = {k: args[k] for k in ("build", "args", "kw", "makers", "deps", "probe") if k in args}
    extra = {"request": request, "deps": {f"{d['kind']}_{d['name']}": d.get("key") for d in args.get("deps") or []}}
    try:
        PD.make(tmp, args["kind"], args["name"], build, a, kw, table=args.get("table"),
                files=args.get("files") or (), palette=args.get("palette"), makers=args.get("makers") or (),
                extra=extra)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)         # a failed make leaves nothing in the part folder
        raise
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    t2 = time.perf_counter()
    return {"out": out, "clean": round(t1 - t0, 3), "make": round(t2 - t1, 3)}
