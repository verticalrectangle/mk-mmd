"""A look change made on the built scene (docs/design.md: Building). When the last build's stamp holds for everything
but the tables only the shots stage reads of a look (`[vector]`, `[[medium]]`, and of `[[shot]]` entries the look's
keys: mkmmd.core.shotspec.LOOK; mkmmd.core.buildstamp.looks), `mk build` opens the scene that build saved instead of
building it again (`run`, the `build_look` op): every shot's and window's look normalised again from today's tables
(shots.relook, every camera kept), the bake's records of them written (bake.relook) and the scene saved. The scene and
the bake come out as a build of the same mk.toml makes them, to the bit.

Why the saved scene and not the bake alone: `mk look` draws from the scene's shot table (scene["mk_shots"]), and a
later camera change made on the saved scene (recamera.py) keeps the looks the scene holds, so the scene must hold
today's. What the full build kept for it (`look` in its stamp): the materials of each cast member's meshes as the
shots stage found them (shots._owned), which a model's rules (`asset`) take; the stages after shots may add others."""
import json
import os
import time

import bpy

from ..runtime import CTX


def run(args):
    """The `build_look` op on the scene the last build saved: the looks made again from today's tables with
    `args["owned"]` (what the build's shots stage found of the cast's materials), the bake's records of them written
    when the build's `args["stages"]` bake, the scene saved. Answers {stages, seconds, log, reads}, or {refused: why}
    (the scene and the bake untouched on disk) when the look reads what the built scene cannot answer as a build."""
    from . import Ctx, bake as BK, reads as RD, shots as SH
    t0 = time.time()
    RD.start(CTX["project"])
    ctx = Ctx({"project": CTX["project"], "config": CTX["config"], "args": args})
    sc = bpy.context.scene
    seconds, report = {}, {}
    t = time.time()
    RD.stage("shots")
    try:
        report["shots"] = SH.relook(ctx, args["owned"])
    except SH.Refused as e:
        return {"refused": str(e)}
    for check in ctx.before_save:                  # the looks' patterns and rules, on the finished scene
        check()
    seconds["shots"] = round(time.time() - t, 2)
    blend = bpy.data.filepath
    bake = os.path.splitext(blend)[0] + ".bake"
    if "bake" in ctx.stages and os.path.isdir(bake):
        t = time.time()
        RD.stage("bake")
        try:
            report["bake"] = BK.relook(ctx, bake)
        except BK.Unanswered as e:
            return {"refused": str(e)}
        seconds["bake"] = round(time.time() - t, 2)
    t = time.time()
    RD.stage("save")
    sc.frame_set(ctx.frame0)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    if "bake" in report:                           # the bake is this scene's: `mk render` draws from a bake that is
        os.utime(os.path.join(bake, "bake.json"))  # as new as its scene, and the scene was saved after it
    seconds["save"] = round(time.time() - t, 2)
    seconds["op"] = round(time.time() - t0, 2)
    ctx.log("looks made again", seconds)
    return {"stages": report, "seconds": seconds, "log": ctx.log_lines, "reads": RD.collect()}
