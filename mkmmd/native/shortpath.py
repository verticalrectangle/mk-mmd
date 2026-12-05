"""The native build's short paths (docs/design.md: Building; docs/native_build.md: "The short paths"): a change to
some shots' cameras alone, or to a look alone, made on the build the last native build left instead of running the
stages from shots on again.

The rule is Blender's (mkmmd.core.buildstamp: `camera_change`, `look_change`), on the record the native stamp keeps
(mkmmd.native.stamps.Build: `note`, `_record`): the top-level tables each stage read (but what it took through the
cut's plan, which the rule makes again), what the shots stage read of the scene (`<stamp>/shots.json`), what reads a
shot camera on the finished scene (mkmmd.blender.build.recamera.facts) and the cast's materials as the shots stage
found them. Everything else every stage read must be as it was: the stamp's own check with the changed tables' reads
left to the rule (`Build._short`).

The path starts from what the last build kept after `save` (the scene, the context, the scene's hand-over: the stamp's
keep), so the build goes on as a build that ran every stage would: `cameras` makes the cameras of the changed shots
again from what the shots stage read (shots.replay, the markers, the shot table, the scene camera with them), `looks`
every shot's and window's look (shots.relook, every camera kept). Cameras: then clip and save run as in a whole build
(`build.run`), and the bake holds the remade cameras' rows and clip search alone (mkmmd.native.camerabake). Looks:
bake.json's records of the looks are written (bake.relook), the save runs as in a whole build (what it keeps is what
a whole build keeps after `save`: a camera path may start from it), then every shot camera's clip keys go on from the
last search (`clip.json`) and the scene file is saved again, as the bake stage keys and saves it. The scene file and
the bake are
those of a whole build of the same mk.toml, to the bit (`mk build --native --verify-stamps`). A path that cannot be
made (a camera reads what the shots stage never read, a look the built scene cannot answer) builds by the stamp's
rule instead, saying why."""
import contextlib
import json
import os
import sys
import time

from . import build as NB
from . import stamps as ST


def run(stamp, job, project=None):
    """The short path `stamp.short` names, on the build the last one kept after `save`: the build's report (as a
    whole build's, its `stamps` saying which path ran and why, `cameras` or `looks` what was made again), the stamp
    written for today's tables. None when the path cannot be taken: `stamp.go` has set the build up to run by the
    stamp's rule (the report's `stamps.short` says why)."""
    from ..blender.build import recamera as RC
    from ..blender.build import shots as SH
    from ..blender.build import targets
    from . import partmaker
    kind, got = stamp.short
    base = stamp.base
    if not stamp.restore_saved():
        stamp.base = base
        stamp.go(project, "no scene kept after save")
        return None
    t0, c0 = time.time(), ST._cpu()
    view = ST.wrap(stamp.data0)                    # the kept context's tables are today's (stamps._reattach)
    job["project"]["data"] = view
    if project is not None:
        project.data = view
    sc = stamp.scene()
    ctx = NB.new_ctx(job, sc)
    ctx.project_obj = project
    ctx.part_maker = partmaker.Maker(ctx)
    try:
        stamp.restore(ctx)
        targets.CAMERA.clear()
        targets.CAMERA.update(getattr(ctx, "camera_targets", ()))
        t = time.time()
        try:
            with contextlib.redirect_stdout(sys.stderr):  # the stage's log lines: stdout is the report's
                if kind == "cameras":
                    with open(got["samples"], encoding="utf-8") as fh:
                        kept = json.load(fh)
                    shots = SH.replay(ctx, got["shots"], kept)
                    cams = sorted(c for e in json.loads(ctx.sc.scene["mk_shots"]) if e["name"] in got["shots"]
                                  for c in e["cameras"].values())
                    for c in cams:                 # as the shots stage leaves them (recamera.facts: touched later)
                        ctx.camera_states[c] = RC._state(ctx.sc, ctx.sc.objects[c])
                    held = ST._fc_names(sc.m)      # the removed cameras' curves stay in the model's table (it only
                    sc._new_fc = {i for i in sc._new_fc if i in held}   # grows): new curves are those actions hold,
                    sc._true_flags = {i: v for i, v in sc._true_flags.items() if i in held}   # as a keep has them
                else:
                    ctx.before_save[:] = [f for f in ctx.before_save if not _looks_check(f, SH)]
                    shots = SH.relook(ctx, got["owned"])
                    baked = _relook_bake(ctx)
        except (SH.Missing, SH.Refused, LookupError) as e:
            stamp.base = base
            job["project"]["data"] = stamp.data0
            stamp.go(project, f"{kind} not made on the saved scene: {e}")
            return None
        made = round(time.time() - t, 2)
        if kind == "cameras":                     # the bake: their rows alone (camerabake), its trace kept
            after, kept = [s for s in ("clip", "save") if s in stamp.stages], [s for s in ("bake",) if s in stamp.stages]
        else:                                      # the bake's records of the looks are written: the bake stands
            after, kept = ["save"], [s for s in ("clip", "bake") if s in stamp.stages]
        stamp.resume(stamp.stages.index(after[0]), _why(kind, got), kept)
        report, failed = NB.run(ctx, after, stamp=stamp)
        if kind == "cameras" and kept and failed is None:
            rep, failed = _camera_bake(ctx, cams, stamp)
            report.update(rep)
        if kind == "looks" and baked is not None and failed is None:
            report["bake"] = baked
            report["keys_save"] = {"seconds": _clip_keys(ctx)}
        if failed is None:
            stamp.note(ctx)
    finally:
        ctx.part_maker.close()
    old = stamp.old["result"].setdefault("stages", {})
    old["shots"] = dict(old.get("shots") or {}, **shots) if kind == "cameras" else \
        dict(shots, seconds=(old.get("shots") or {}).get("seconds"))
    res = NB._result(ctx, report, failed, parts=ctx.part_maker.stats)
    what = {"shots": got["shots"], "made": cams} if kind == "cameras" else {"tables": got["tables"]}
    res[kind] = dict(what, seconds={"made": made, **{s: r.get("seconds") for s, r in report.items()}})
    res = stamp.short_finish(res, ("shot",) if kind == "cameras" else tuple(got["tables"]))
    res["stamps"]["short"] = {"taken": kind, "why": _why(kind, got)}
    res["stamps"]["wall"] = round(time.time() - t0, 1)
    res["stamps"]["cpu"]["short"] = round(ST._cpu() - c0, 2)
    return res


def _camera_bake(ctx, cams, stamp):
    """The camera path's bake: the remade cameras' rows written into the last bake and their clip_start keyed
    (mkmmd.native.camerabake), the scene file saved with those keys; the whole bake stage when that cannot be made.
    ({"bake": its report}, None or the failure as `build.run` gives it)."""
    from . import camerabake as CB
    t0, c0 = time.perf_counter(), NB._cpu()
    with contextlib.redirect_stdout(sys.stderr):  # the log's lines: stdout is the report's
        try:
            with ST.behalf():                  # the cameras' rows in place of the bake kept: its writes noted
                rep = CB.run(ctx, cams)
        except CB.Refused as e:
            ctx.log(f"bake: the cameras' rows alone could not be written ({e}): the whole bake")
            stamp.runs("bake")
            return NB.run(ctx, ["bake"], stamp=stamp)
        ctx.cpu["bake"] = NB._cpu() - c0
        rep["seconds"] = round(time.perf_counter() - t0, 2)
        ctx.log("bake", "the cameras' rows", rep)
    return {"bake": rep}, None


def _relook_bake(ctx):
    """The look path's bake: bake.json's records of the looks written again (mkmmd.blender.build.bake.relook: its shot
    table, windows and the screen pass's samples per look; raises Unanswered when a look reaches what only the bake's
    loop writes). Its report, None without a bake."""
    from ..blender.build import bake as BK
    bake = NB.bake_path(ctx.path(ctx.out))
    if "bake" not in ctx.stages or not os.path.isdir(bake):
        return None
    return BK.relook(ctx, bake)


def _clip_keys(ctx):
    """Every shot camera's clip_start keyed from the last bake's clip search (`<out folder>/clip.json`: the cameras did
    not change) on the scene the save left on frame0 and the scene file saved again, as the bake stage keys and saves
    it (`build._bake`), in place of the bake kept (`stamps.behalf`). Its seconds."""
    t = time.perf_counter()
    out = ctx.path(ctx.out)
    scene = NB.scene_path(out)
    with ST.behalf(), contextlib.redirect_stdout(sys.stderr):
        with open(os.path.join(os.path.dirname(NB.bake_path(out)), "clip.json"), encoding="utf-8") as fh:
            keys = json.load(fh)["keys"]
        sc = ctx.sc
        for k in keys:
            coll, name = k["owner"]
            sc.key(getattr(sc, coll)[name], k["path"], k["index"], k["frames"], k["values"], interp=k["interp"])
        sc.save(scene)
        os.utime(os.path.join(NB.bake_path(out), "bake.json"))   # newer than the scene file: not stale
    return round(time.perf_counter() - t, 2)


def _looks_check(f, SH):
    """The shots stage's check of the looks' patterns (`shots._run`'s), which `relook` puts in again."""
    return getattr(f, "__module__", None) == SH.__name__ and getattr(f, "__qualname__", "").startswith("_run.")


def _why(kind, got):
    if kind == "cameras":
        return f"only the cameras of {', '.join(got['shots'])} changed"
    return f"only looks changed ({', '.join(got['tables'])})"
