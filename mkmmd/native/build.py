"""The native build: `mk build`'s stages (`mkmmd.blender.build`) run in this process on the native scene
(`mkmmd.native.scn_native`), with no Blender: `mk build --native` (`build`), and a run of some stages on a scene file
(`main`, the stage proofs):

    python -m mkmmd.native.build PROJECT_DIR SCENE_DIR OUT_DIR --stage yarn [--stage ...] [--parts PARTS_DIR]
        [--dumps DIR] [--out BLEND]

Both are one loop (`run`): the stages of `STAGES` asked for, in its order, each `mkmmd.blender.build.<stage>.run(ctx)`
but the last three, which are native here: `clip` leaves the clip search to the bake (`mkr-rig bake --clip`, as
Blender's clip stage leaves it to the bake's loop); `save` writes the scene file `<out minus .blend>.scene/` (no
.blend); `bake` writes `<out minus .blend>.bake/` with `mkmmd.native.bake.assemble` (the rows and the clip search by
`mkr-rig bake --clip`), keys the cameras' `clip_start` from the search (clip.json, as Clip.key keys them) and saves the
scene file again. A stage that raises stops the loop: `failed` names it and why. With MK_STAGE_DUMPS=DIR the scene file
after every stage goes to DIR/<NN>_<stage>/ (`sc.save`) and a line to DIR/stages.jsonl, as Blender's side writes them
(`mkmmd.blender.build.stagedump`, plus `"native": true`; MK_STAGE_DUMPS_SCENES=0 writes the lines only). With
MK_STAGE_PROFILE=DIR (`--profile DIR` of a stage proof) each stage runs under cProfile on the process's CPU clock:
DIR/<stage>.txt (the top 25 by cumulative CPU; this thread only, the solvers' and mkr-rig's children not counted) and
DIR/<stage>.prof (pstats).

- The whole build starts from `START`, the scene file of the file Blender's build starts from (mk's empty start file,
  `mkmmd.bridge.empty_blend`, recorded: start/README), its `file` set to where mk keeps that file; the scene stage
  clears it as on Blender's side. The stage proofs start from a scene file (a golden's dump after the stage before).
- Parts: `mkmmd.native.parts.folder(ctx.cache)` (`$MK_PARTS`, else the project's `.mk/cache/parts`); `--parts` names
  the folder for a stage proof. A part that misses or is stale is made by `mkmmd.native.partmaker.Maker` (one Blender,
  started on the first miss, closed at the end); a stage proof has none (`sc.part` refuses, naming the part).
- `mkr-rig`: the binary beside the library `mkmmd.native.rig` loads (`MK_RIG_LIB`, else the repository's
  `mkr/target/release/`): one build of both.
- What the bake's assembler still borrows from a Blender bake comes from MK_NATIVE_BORROW=<a Blender bake of the same
  scene>; without it a bake that needs something borrowed fails naming it (`mkmmd.native.bake.assemble`). The
  assembler's view LUT parts come from the part maker, its bend fit's store is `<ctx.cache>/bend_native`.
- The stamp (`mkmmd.native.stamps`): a stage whose reads (the tables through `ctx.data`, the files, the code) are as
  the last native build of the same out left them is restored from what that build kept, not run; the first stage
  whose reads changed runs, and every stage after it (`force`: all run). Not native: the cameras and looks made
  again on the saved scene (`mk build` on a .blend).

The stages are imported with `blender_stubs()` in place: a `bpy` that raises on any attribute (a stage that still
reaches Blender fails loudly, naming what it touched) and a `mathutils` that is `mkmmd.scn.xf`'s classes.

A stage proof's context (`context`) is what the stages before it leave in a build, made by the stages' own helpers
from the scene file and the parts (`parts` folder, `model_` or `cast_`, `set_`, `prop_` + name): the members by
`cast.member` (found by the maker's names), the sets as `sets.Set` and the props by `props.held` (with the part's
`measure`) from the part's `returns` (or, for a part made before `returns`, its root and card); the parts the scene
holds in the build's order with their names (for the bake) and their mesh dumps. What the pose stage keeps on a
member (base, ik, hands, ...), wear's `worn`, flight's `flights` are not in a scene file: prove a later stage with
the stages from pose on in one run (`--stage pose,motion,flight,perform --dumps DIR` from the dump after cast)."""

import argparse
import json
import os
import sys
import time
import traceback
import types

from ..scn import xf

START = os.path.join(os.path.dirname(os.path.abspath(__file__)), "start")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the mkmmd package's folder


class BlenderTouched(RuntimeError):
    pass


def blender_stubs():
    """`bpy` raising on every attribute, `bpy_extras`' names raising when called (a module that imports them, as the
    bake's look records do, imports), `mathutils` as xf's classes (only when Blender's own are not there)."""
    if "bpy" not in sys.modules:
        class _Bpy(types.ModuleType):
            def __getattr__(self, k):
                if k.startswith("__"):
                    raise AttributeError(k)
                raise BlenderTouched(f"bpy.{k} reached outside Blender (a stage not ported to mkmmd.scn)")
        sys.modules["bpy"] = _Bpy("bpy")
    if "bpy_extras" not in sys.modules:
        class _Extras(types.ModuleType):
            def __getattr__(self, k):
                if k.startswith("__"):
                    raise AttributeError(k)
                where = f"{self.__name__}.{k}"

                def touched(*a, **kw):
                    raise BlenderTouched(f"{where} reached outside Blender (a stage not ported to mkmmd.scn)")
                return touched
        for name in ("bpy_extras", "bpy_extras.object_utils"):
            sys.modules[name] = _Extras(name)
        sys.modules["bpy_extras"].object_utils = sys.modules["bpy_extras.object_utils"]
    if "mathutils" not in sys.modules:
        mu = types.ModuleType("mathutils")
        for k in ("Vector", "Matrix", "Quaternion", "Euler"):
            setattr(mu, k, getattr(xf, k))
        mu.bvhtree, mu.kdtree = xf.bvhtree, xf.kdtree
        sys.modules["mathutils"] = mu
        sys.modules["mathutils.bvhtree"] = xf.bvhtree
        sys.modules["mathutils.kdtree"] = xf.kdtree


def rig_bin():
    """The `mkr-rig` binary: beside the library `mkmmd.native.rig` loads."""
    from . import rig
    return rig.library_path().parent / "mkr-rig"


def unready():
    """Why the native build cannot run here, else None: its library is missing or of another interface version
    (`mkmmd.native.rig.lib`), or the `mkr-rig` beside it (the bake's) is not built."""
    from . import rig
    try:
        rig.lib()
    except rig.RigError as e:
        return str(e)
    b = rig_bin()
    return None if b.is_file() else f"mkr-rig not found: {b} (build it: cargo build --release -p mkr-rig)"


def config():
    """The job's configuration as `mkmmd.bridge.run` gives Blender's build: the model addon, the assets, the solvers'
    Python (this one), Blender's memory share."""
    from .. import config as CFG
    cfg = CFG.load()
    return {"mmd_addon": cfg.get("mmd_addon"), "assets": cfg.get("assets"), "python": sys.executable,
            "blender_memory": cfg.get("blender_memory")}


def new_ctx(job, sc, parts=None):
    """Blender's build context (`mkmmd.blender.build.Ctx`) on the native scene `sc`; `parts`: the part folders
    (default `parts.folder(ctx.cache)`)."""
    blender_stubs()
    from ..blender import build as B
    from . import parts as P
    ctx = B.Ctx(job, scene=sc)
    sc.ctx = ctx
    sc.parts_dir = parts or P.folder(ctx.cache)
    return ctx


def scene_path(out):
    """The scene file the native save writes for a build saving to `out` (a .blend path)."""
    return os.path.splitext(out)[0] + ".scene"


def bake_path(out):
    """The bake folder of a build saving to `out`: beside it, as Blender's bake stage puts it."""
    return os.path.splitext(out)[0] + ".bake"


NATIVE_CHECKS = {"clip": [], "save": [], "bake": ["mkmmd.native.bake"]}    # where `refusal` asks the stages done here


def last_build(out):
    """Which backend made the scene a build saving to `out` (a .blend path) left: ("native", the scene file) when the
    native save's record (`<scene file>/build.json`) is there and newer than the .blend (or there is no .blend),
    ("blender", the .blend) when the .blend is there, else None. THE rule for what reads a built scene (mk check,
    mk q, mk build --bake)."""
    scene, record = scene_path(out), os.path.join(scene_path(out), BUILD_RECORD)
    if os.path.isfile(record) and (not os.path.isfile(out) or os.path.getmtime(record) >= os.path.getmtime(out)):
        return "native", scene
    if os.path.isfile(out):
        return "blender", out
    return None


def is_refusal(e):
    """Whether a stage's exception is the native side refusing something (a verb or a value it does not model, Blender
    reached, a kind not implemented natively): Blender's backend would build it. Anything else (a table's error, a
    solver's failure) fails on both backends."""
    from .model_rna import ModelError
    return isinstance(e, (ModelError, BlenderTouched, NotImplementedError))


def refusal(job):
    """What the native side refuses of `job` before building, from the tables alone: (stage, why) of the first of its
    stages whose module's `native_refuses(ctx) -> str | None` answers, else None. `ctx` is the build's context on the
    empty start scene: a check reads the project's tables, not the scene."""
    import importlib
    blender_stubs()
    from ..blender.build import STAGES
    from .scn_native import Scene
    ctx = new_ctx(job, Scene.read(START))
    stages = list(job["args"].get("stages") or STAGES)
    for st in STAGES:
        if st not in stages:
            continue
        mods = NATIVE_CHECKS.get(st, [f"mkmmd.blender.build.{st}"])     # clip, save, bake are done here, natively
        for name in mods:
            check = getattr(importlib.import_module(name), "native_refuses", None)
            why = check(ctx) if check is not None else None
            if why:
                return st, why
    return None


# ------------------------------------------------------------------------------------------------ the stages
def _module_stage(ctx, st):
    import importlib
    return importlib.import_module(f"mkmmd.blender.build.{st}").run(ctx)


def _clip(ctx, st):
    """The clip search is the bake's (`mkr-rig bake --clip`), as Blender's clip stage leaves it to the bake's loop."""
    if "bake" not in ctx.stages:
        raise NotImplementedError("clip without bake: natively the clip search runs in the bake (mkr-rig bake --clip)")
    ctx.clip = "bake"
    return {"in": "bake"}

BUILD_RECORD = "build.json"     # beside scene.json in the saved scene file: {native, saved, blend, parts, mesh_dirs}



def _save(ctx, st):
    """The scene file where the .blend would go (`scene_path`), on frame0 as Blender's save leaves it."""
    out = ctx.path(ctx.out)
    for p in ctx.props.values():               # checks resolve {type = "prop", prop = name} and read use points
        p.root["mk_colliders"] = json.dumps(p.colliders)
        p.root["mk_use"] = json.dumps(p.card.get("use", {}))
    for check in ctx.before_save:
        check()
    from ..blender.build import recamera as RC
    RC.facts(ctx)                              # what reads a shot camera, on the finished scene (a camera change)
    path = scene_path(out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc = ctx.sc
    sc.m._doc["file"] = out                    # the scene as saved to `out` (Blender's dump names the .blend)
    sc.goto(ctx.frame0)
    sc.save(path)
    record = {"native": True, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "blend": out,
              "parts": [[f, m] for f, m in (getattr(ctx, "merged", None) or sc.merged)],
              "mesh_dirs": {k: str(v) for k, v in sc.mesh_dirs.items()}}
    with open(os.path.join(path, BUILD_RECORD), "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False)
    return {"out": path}


def bake_folder(scene, out_dir, *, project, cache, merged, clip=False, maker=None, remap=(), meshes=None,
                handed=None, bend=True, borrow=None, log=None, doc=None, rig_scene=None):
    """THE native bake of a saved scene file (the native build's bake stage, `--native --bake`, a Blender build baked
    natively: build/bake_native.py): `mkmmd.native.bake.assemble` on the scene file `scene` into `out_dir`, `merged`
    the parts in the build's order [(folder, {kind: {part name: scene name}})], `clip`: the clip search too (`mkr-rig
    bake --clip`); `borrow`: a Blender bake of the same scene for what is not native yet (default MK_NATIVE_BORROW);
    `handed`, `meshes`: assemble's (default: the scene file's hand-over); `bend`: the native bend fit, its store
    `<cache>/bend_native`; `mkr-rig` beside the library. Importable without Blender. The report; with the clip,
    `clip_keys` (clip.json's `keys`: the keys `Clip.key` puts on the cameras, {owner, path, index, frames, values,
    interp}), `clip_report` and `clip_reach` (the path of clip.reach.npz, `Reach.save`'s record). `doc`, `rig_scene`:
    the scene file's scene.json and an open `rig` scene of it when the caller holds them (the build: not read again)."""
    from . import bake as NB
    if borrow is None:
        borrow = os.environ.get("MK_NATIVE_BORROW") or None
    rep = NB.assemble(scene, [f for f, _ in merged], out_dir, project=project, borrow=borrow,
                      maps=[m for _, m in merged], clip=clip, rig_bin=rig_bin(), log=log, maker=maker, bend=bend,
                      bend_store=os.path.join(cache, "bend_native"), handed=handed, meshes=meshes, remap=remap,
                      doc=doc, rig_scene=rig_scene)
    if rep.get("clip"):
        with open(rep["clip"], encoding="utf-8") as fh:
            got = json.load(fh)
        rep["clip_keys"], rep["clip_report"] = got["keys"], got.get("report")
        rep["clip_reach"] = os.path.join(os.path.dirname(rep["clip"]), "clip.reach.npz")
    return rep


def _bake(ctx, st):
    """The bake folder (`bake_path`) by `bake_folder` from the saved scene file and the parts merged; the clip
    search's keys on the cameras; the scene file saved again."""
    out = ctx.path(ctx.out)
    scene = scene_path(out)
    if not os.path.isdir(scene):
        raise RuntimeError(f"bake: no scene file at {scene} (the save stage writes it)")
    sc = ctx.sc
    rep = bake_folder(scene, bake_path(out), project=getattr(ctx, "project_obj", None) or ctx.root, cache=ctx.cache,
                      merged=list(getattr(ctx, "merged", None) or sc.merged), clip=ctx.clip == "bake",
                      maker=getattr(ctx, "part_maker", None), remap=getattr(ctx, "remap", ()),
                      meshes=getattr(ctx, "handed_meshes", None), log=ctx.log,
                      doc=sc.m._doc, rig_scene=sc.sync.scene())          # the saved state, held: not read again
    sc.sync.rs = None                          # the assembler left that evaluator on other frames: opened anew if used
    if rep.get("clip_keys"):
        for k in rep["clip_keys"]:
            coll, name = k["owner"]
            sc.key(getattr(sc, coll)[name], k["path"], k["index"], k["frames"], k["values"], interp=k["interp"])
        sc.save(scene)
    return {"out": bake_path(out), **{k: rep[k] for k in ("times", "borrowed", "counts", "sizes", "clip_report",
                                                           "missing_objects") if k in rep}}


def _breathe(ctx, st):
    """The breathe stage; a probe that could not start before the first stage (`build`) fails it here, so the
    stages before it run."""
    err = getattr(ctx, "breathe_start_error", None)
    if err is not None:
        raise err                              # the probe's own refusal (is_refusal: Blender would build it)
    return _module_stage(ctx, st)


DO = {"clip": _clip, "save": _save, "bake": _bake, "breathe": _breathe}


def _dump(ctx, st, rep, root):
    """MK_STAGE_DUMPS: the scene file after stage `st` and its line in stages.jsonl (stagedump.after's)."""
    from ..blender.build import STAGES
    t0 = time.perf_counter()
    if os.environ.get("MK_STAGE_DUMPS_SCENES", "1") != "0":
        ctx.sc.save(os.path.join(root, f"{STAGES.index(st):02d}_{st}"))
    else:
        os.makedirs(root, exist_ok=True)
    line = {"stage": st, "seconds": rep.get("seconds"), "dump": round(time.perf_counter() - t0, 2),
            "report": sorted(k for k in rep if k != "seconds"), "project": ctx.root, "mkmmd": PKG, "native": True,
            "cpu": ctx.cpu.get(st)}
    with open(os.path.join(root, "stages.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _cpu():
    """CPU seconds so far of this process (every thread) and its finished children (solvers, mkr-rig)."""
    import resource
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + c.ru_utime + c.ru_stime


def _profile_write(prof, root, st):
    """MK_STAGE_PROFILE: stage `st`'s cProfile into `root`/<st>.prof and its top 25 by cumulative CPU into <st>.txt."""
    import io
    import pstats
    os.makedirs(root, exist_ok=True)
    prof.dump_stats(os.path.join(root, f"{st}.prof"))
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(25)
    with open(os.path.join(root, f"{st}.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


def run(ctx, stages, dumps=None, raise_failure=False, profile=None, stamp=None):
    """The `stages` asked for, in STAGES' order, on `ctx`: ({stage: its report with `seconds`}, None or the failure
    {stage, error, traceback}); each stage's CPU seconds into `ctx.cpu` (the wall clock is noise on a loaded
    machine). `dumps`: MK_STAGE_DUMPS's folder (after each stage that finished). `raise_failure`: a stage's exception
    propagates (the stage proofs' traceback) instead. `profile`: MK_STAGE_PROFILE's folder (each stage under cProfile,
    `_profile_write`). `stamp`: the build's `mkmmd.native.stamps.Build`, told when each stage starts, ends or fails.
    What the stages print (the build log's `BUILD` lines) goes to stderr: stdout is the report's."""
    import contextlib
    from ..blender.build import STAGES
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"no stage {unknown[0]!r} (the stages: {' '.join(STAGES)})")
    report = {}
    if not hasattr(ctx, "cpu"):
        ctx.cpu = {}
    with contextlib.redirect_stdout(sys.stderr):
        for st in STAGES:
            if st not in stages:
                continue
            if stamp is not None:
                stamp.before(ctx, st)
            t0, c0 = time.perf_counter(), _cpu()
            prof = None
            if profile:
                import cProfile
                prof = cProfile.Profile(time.process_time)
                prof.enable()
            try:
                rep = DO.get(st, _module_stage)(ctx, st) or {}
            except Exception as e:  # noqa: BLE001  (any stage's failure: the build reports it, naming the stage)
                if stamp is not None:
                    stamp.failed(st)
                if raise_failure:
                    raise
                return report, {"stage": st, "error": f"{type(e).__name__}: {e}", "refusal": is_refusal(e),
                                "traceback": traceback.format_exc()}
            finally:
                if prof is not None:
                    prof.disable()
                    _profile_write(prof, profile, st)
            rep["seconds"] = round(time.perf_counter() - t0, 2)
            ctx.cpu[st] = round(_cpu() - c0, 2)
            report[st] = rep
            if dumps:
                _dump(ctx, st, rep, dumps)
            ctx.log(st, "done")
            if st == "shots":                  # the cameras as the stage left them (recamera.facts: touched later)
                from ..blender.build import recamera as RC
                RC.watch(ctx)
            from ..blender.build import targets
            ctx.camera_targets = sorted(targets.CAMERA, key=repr)   # carried by a keep: recamera.facts reads them
            if stamp is not None:
                stamp.after(ctx, st, rep)
    return report, None


def _started(sc):
    """START as Blender's build has it: its `file` the start file mk keeps (`mkmmd.bridge.empty_blend`)."""
    from .. import config as CFG
    sc.m._doc["file"] = str(CFG.cache_dir() / "empty.blend")


def build(job, project=None, force=False):
    """`mk build --native`: the job `mk build` gives Blender ({project, config, args}: stages, out, cache, ...) built in
    this process from START, or from what the last build kept (`mkmmd.native.stamps`; `force`: every stage runs):
    Blender's build report ({stages, log, frames, frame0}) with `parts` (the part maker's record), `stamps` (each
    stage run or restored, and why) and, when a stage failed, `failed` {stage, error}."""
    blender_stubs()
    from . import partmaker
    from . import stamps as ST
    from .scn_native import Scene
    stamp = ST.start(job, project, force=force)        # the tables traced from here on (stamps on)
    if stamp.unchanged:
        return stamp.result()
    if stamp.short:                                    # cameras or looks alone: made on the saved scene
        from . import shortpath
        res = shortpath.run(stamp, job, project)
        if res is not None:
            return res
    from ..blender.build import targets
    targets.CAMERA.clear()                             # as Blender's build begins (recamera.facts)
    try:
        sc = stamp.scene()
        if sc is None:
            sc = Scene.read(START)
            _started(sc)
        ctx = new_ctx(job, sc)
        ctx.project_obj = project                      # the loaded mkmmd.project.Project, when the caller holds one
        stages = list(job["args"].get("stages") or ctx.stages)
        ctx.part_maker = partmaker.Maker(ctx)
        try:
            if "breathe" in stages and not ctx.probe:  # the other palette's build beside this one (breathe.py)
                from ..blender.build import breathe
                try:
                    breathe.start(ctx)
                except Exception as e:  # noqa: BLE001  (the breathe stage's failure, when it comes: _breathe)
                    ctx.breathe_start_error = e
            stamp.restore(ctx)
            targets.CAMERA.update(getattr(ctx, "camera_targets", ()))
            report, failed = run(ctx, stamp.to_run(stages), os.environ.get("MK_STAGE_DUMPS"),
                                 profile=os.environ.get("MK_STAGE_PROFILE"), stamp=stamp)
            if failed is None:
                stamp.note(ctx)
            if ctx.probe and failed is None:           # a breathe probe: saved for the build that started it
                from ..blender.build import breathe
                breathe.save_probe(ctx)
        finally:
            ctx.part_maker.close()
    except BaseException:
        stamp.close()
        raise
    return stamp.finish(_result(ctx, report, failed, parts=ctx.part_maker.stats))


def bake_again(project_dir, scene, out, cache):
    """`mk build --native --bake`: the saved scene file `scene` baked again (the bake stage alone, as `mk build
    --bake`: the clip keys the scene holds), with the context a stage proof has (the parts merged, by `context`) and
    the build's part maker, as `build` has it: the bake takes its LUT parts from the part cache (Blender starts only
    for a part missing or stale), never borrowing them."""
    from . import partmaker
    from .scn_native import Scene
    sc = Scene.read(scene)
    ctx = context(project_dir, sc, args={"out": out, "cache": cache, "stages": ["bake"]}, scene=scene)
    ctx.part_maker = partmaker.Maker(ctx)
    try:
        return _result(ctx, *run(ctx, ["bake"]), parts=ctx.part_maker.stats)
    finally:
        ctx.part_maker.close()


def _result(ctx, report, failed, **more):
    """Blender's build report ({stages, log, frames, frame0}), `native`, `more`, and `failed` {stage, error} (its
    traceback to stderr)."""
    res = {"stages": report, "log": ctx.log_lines, "frames": [ctx.start, ctx.end], "frame0": ctx.frame0,
           "native": True, "cpu": getattr(ctx, "cpu", {}), **more}
    if failed is not None:
        print(failed.pop("traceback"), file=sys.stderr, flush=True)
        res["failed"] = failed
    return res


# ------------------------------------------------------------------------------------- a stage proof's context
def _part(parts, kinds, name):
    """(folder, part.json) of the first of `kinds` with a part `name` in `parts`, else (None, None)."""
    for kind in kinds:
        folder = os.path.join(parts, f"{kind}_{name}")
        p = os.path.join(folder, "part.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return folder, json.load(f)
    return None, None


def _scene_names(part):
    """{object name in the part: name in the build's scene} (part.json `renamed`: build name -> part name)."""
    return {p: b for b, p in ((part.get("renamed") or {}).get("objects") or {}).items()}


def context(project_dir, sc, parts=None, args=None, config_=None, scene=None):
    """The build's context for `sc` (a scn_native.Scene read from a build's scene file) and the project in
    `project_dir`, with what the stages before left (module docstring): the cast, the props, the parts merged (for
    the bake) and their mesh dumps. `scene`: the folder `sc` was read from; when a native save wrote it, its record
    (BUILD_RECORD) gives the parts merged in the build's order and every mesh dump the build held (a copy's model
    or a mesh a stage made, which the tables do not name)."""
    blender_stubs()
    from ..blender.build import cast as CAST
    from ..blender.build import props as PROPS
    from ..blender.build import sets as SETS
    from ..core import propcard as PC
    from . import partmaker
    from . import parts as P
    from ..project import Project

    proj = Project.load(project_dir)
    ctx = new_ctx({"project": proj.to_job(), "args": dict(args or {}),
                   "config": dict(config_ if config_ is not None else config())}, sc, parts)
    parts = sc.parts_dir
    obs = sc.objects
    items = [("set", ("set",), s["name"], s) for s in ctx.data.get("set", [])]
    items += [("prop", ("prop",), s["name"], s) for s in ctx.data.get("prop", [])]
    items += [("prop", ("prop",), f"{s.get('name')}_{i}", s) for s in ctx.data.get("scatter", [])
              for i in range(int(s.get("count", 0)))]
    items += [("cast", ("model", "cast"), s["name"], s) for s in ctx.data.get("cast", [])]
    merged = []
    for kind, kinds, name, spec in items:
        folder, part = _part(parts, kinds, name)
        if part is None:
            continue
        names = _scene_names(part)
        if names.get(part["root"], part["root"]) not in obs:
            continue                                     # a part the scene does not hold: left out
        mapping = {k: {p: b for b, p in v.items()} for k, v in (part.get("renamed") or {}).items()}
        merged.append((folder, mapping))
        sc.part_origin.update(partmaker.origins(part, mapping, part.get("kind", kinds[0]), name))
        for ob, rel in (part.get("meshes") or {}).items():
            sc.mesh_dirs.setdefault(names.get(ob, ob), os.path.join(folder, rel))
        got = P.decode(part["returns"], sc._datablock, mapping) if "returns" in part else None
        if kind == "cast":
            ctx.cast[name] = CAST.member(ctx, spec)
        elif kind == "set":
            root, _, card = got if got is not None else (obs[names.get(part["root"], part["root"])], None,
                                                         part["card"])        # a part made before `returns`
            ctx.sets[name] = SETS.Set(name, root, card)
        else:
            made = (part.get("request") or {}).get("files") or ()
            if (json.dumps(P.unplaced("prop", part.get("table") or {}, made), sort_keys=True)
                    != json.dumps(P.unplaced("prop", spec, made), sort_keys=True)):
                # a part is kept while what makes it is the same (its key leaves out what places it, `at` to
                # `scale`): it holds the table it was made from, which may place it elsewhere
                raise ValueError(f"prop {name!r}: its part was made from another table: its card is not this build's")
            if got is not None:
                root, card = got
            else:                                        # a part made before `returns`: its card as dumped
                root, card = obs[name], PC.merge_extra(part["card"], spec.get("card_extra"))
            ctx.props[name] = PROPS.held(name, root, card, measured=part.get("measure"))
    rec = os.path.join(scene, BUILD_RECORD) if scene else None
    if rec and os.path.isfile(rec):
        with open(rec, encoding="utf-8") as fh:
            got = json.load(fh)
        merged = [(f, m) for f, m in got["parts"]]
        sc.mesh_dirs.update(got["mesh_dirs"])
    ctx.merged, ctx.project_obj = merged, proj
    return ctx


# What a context holds from the project and the run, not from the stages: not kept by `state_out`.
NOT_STATE = {"project", "data", "root", "fps", "frame0", "duration", "end", "start", "settle", "cache", "out",
             "stages", "python", "assets", "palette", "probe", "probe_ready", "member", "log_lines", "t0", "sc",
             "start_file", "part_maker", "merged", "remap", "handed_meshes", "cpu", "breathe_start_error",
             "project_obj"}


def state_out(ctx, path):
    """What the stages left on `ctx` (every attribute but NOT_STATE: the members, props, sets, flights...) pickled into
    `path`, the scene's datablocks by collection and name, `ctx` itself as the context it is set on, a function made
    inside another (a check in `ctx.before_save`) by its code's place and its closure (`_local_function`): (the
    attributes kept, {attribute: why not})."""
    import io
    import pickle
    from .model_objects import ID

    class P(pickle.Pickler):
        def persistent_id(self, x):
            if x is ctx:
                return ("ctx",)
            if isinstance(x, ID) and getattr(x, "KIND", None):
                return (x.KIND, x.name)
            if type(x).__module__.startswith("mkmmd.native.") and not isinstance(x, (type, dict, list)):
                raise pickle.PicklingError(f"a {type(x).__name__} handle of the native scene")
            return None

        def reducer_override(self, x):
            if isinstance(x, types.FunctionType) and "<locals>" in x.__qualname__:
                c = x.__code__
                return _local_function, (x.__module__, c.co_qualname, c.co_firstlineno, x.__defaults__,
                                         tuple(cell.cell_contents for cell in x.__closure__ or ()))
            return NotImplemented
    kept, left = {}, {}
    for k, v in vars(ctx).items():
        if k in NOT_STATE:
            continue
        buf = io.BytesIO()
        try:
            P(buf).dump(v)
        except Exception as e:  # noqa: BLE001  (an attribute that does not pickle: named, not kept)
            left[k] = f"{type(e).__name__}: {e}"
            continue
        kept[k] = buf.getvalue()
    with open(path, "wb") as fh:
        pickle.dump(kept, fh)
    return sorted(kept), left


def _local_function(module, qualname, line, defaults, cells):
    """A function made inside another, as `state_out` kept it: its code found in `module` by name and line."""
    import importlib
    mod = importlib.import_module(module)
    todo = [v.__code__ for v in vars(mod).values() if isinstance(v, types.FunctionType)]
    todo += [f.__code__ for v in vars(mod).values() if isinstance(v, type) for f in vars(v).values()
             if isinstance(f, types.FunctionType)]
    while todo:
        c = todo.pop()
        if c.co_qualname == qualname and c.co_firstlineno == line:
            return types.FunctionType(c, vars(mod), c.co_name, defaults, tuple(types.CellType(v) for v in cells))
        todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
    raise ValueError(f"{module}: no function {qualname} on line {line} (its code changed since it was kept)")


def state_in(ctx, path):
    """The attributes `state_out` kept, set on `ctx` with their datablocks from `ctx.sc` by name."""
    import io
    import pickle
    sc = ctx.sc

    class U(pickle.Unpickler):
        def persistent_load(self, pid):
            if pid == ("ctx",):
                return ctx
            kind, name = pid
            return sc._datablock(kind, name)
    with open(path, "rb") as fh:
        kept = pickle.load(fh)
    for k, b in kept.items():
        setattr(ctx, k, U(io.BytesIO(b)).load())
    return sorted(kept)


def _stages(values):
    return [s for v in values for s in v.split(",") if s]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mkmmd.native.build",
                                 description="Run stages of mk build natively on a scene file and save the scene.")
    ap.add_argument("project")
    ap.add_argument("scene", help="the scene file to start from (a build's dump after the stage before; `-`: START, "
                                  "the file a whole build starts from)")
    ap.add_argument("out", help="where the scene file is saved after the stages")
    ap.add_argument("--stage", action="append", required=True,
                    help="a stage (repeatable, or a comma list): run in mk build's order")
    ap.add_argument("--parts", help="the part folders (default: parts.folder of the project's cache)")
    ap.add_argument("--dumps", help="the scene file after every stage into DIR/<NN>_<stage>/ (MK_STAGE_DUMPS)")
    ap.add_argument("--profile", help="each stage under cProfile into DIR/<stage>.txt and .prof (MK_STAGE_PROFILE)")
    ap.add_argument("--out", dest="blend",
                    help="the build's .blend path for save and bake (default: OUT.blend: OUT.scene, OUT.bake)")
    ap.add_argument("--remap", action="append", default=[], metavar="OLD=NEW",
                    help="the bake: a path prefix of the scene file read as NEW (a scene built in another folder)")
    ap.add_argument("--meshes", help="the bake: mesh dumps by object name of the meshes the stages before made "
                                     "(until they hand them over natively)")
    ap.add_argument("--state-in", help="the context's state a run before kept (--state-out), set before the stages")
    ap.add_argument("--state-out", help="the context's state after the stages (state_out) into this file")
    ap.add_argument("--make-parts", action="store_true",
                    help="a part that misses or is stale is made (the part maker: one Blender), as in mk build --native")
    a = ap.parse_args(argv)
    from .scn_native import Scene
    stages = _stages(a.stage)
    t0 = time.perf_counter()
    sc = Scene.read(START if a.scene == "-" else a.scene)
    if a.scene == "-":
        _started(sc)
    t1 = time.perf_counter()
    blend = os.path.abspath(a.blend or os.path.normpath(a.out) + ".blend")
    ctx = context(a.project, sc, a.parts, args={"out": blend}, scene=None if a.scene == "-" else a.scene)
    ctx.remap = [tuple(r.split("=", 1)) for r in a.remap]
    if a.meshes:
        ctx.handed_meshes = {n: os.path.join(a.meshes, n) for n in os.listdir(a.meshes)}
    if a.state_in:
        state_in(ctx, a.state_in)
    t2 = time.perf_counter()
    if a.make_parts:
        from . import partmaker
        ctx.part_maker = partmaker.Maker(ctx)
    try:
        report, _ = run(ctx, stages, a.dumps or os.environ.get("MK_STAGE_DUMPS"), raise_failure=True,
                        profile=a.profile or os.environ.get("MK_STAGE_PROFILE"))
    finally:
        if a.make_parts:
            ctx.part_maker.close()
    state = state_out(ctx, a.state_out) if a.state_out else None
    t3 = time.perf_counter()
    sc.save(a.out)
    t4 = time.perf_counter()
    one = len(stages) == 1
    secs = {st: r.pop("seconds") for st, r in report.items()}
    out = {"stage": stages[0] if one else stages, "report": report[stages[0]] if one else report,
           "seconds": {"read": t1 - t0, "context": t2 - t1, "stage": secs[stages[0]] if one else secs,
                       "stages": t3 - t2, "save": t4 - t3},
           "cpu": ctx.cpu, "sample": sc.times, "sync": sc.sync.times,
           "unsettled": {" ".join(k): v for k, v in sc.sync.unsettled.items()}}
    if state is not None:
        out["state"] = {"kept": state[0], "not_kept": state[1]}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
