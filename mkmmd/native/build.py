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
(`mkmmd.blender.build.stagedump`, plus `"native": true`; MK_STAGE_DUMPS_SCENES=0 writes the lines only).

- The whole build starts from `START`, the scene file of the file Blender's build starts from (mk's empty start file,
  `mkmmd.bridge.empty_blend`, recorded: start/README), its `file` set to where mk keeps that file; the scene stage
  clears it as on Blender's side. The stage proofs start from a scene file (a golden's dump after the stage before).
- Parts: `mkmmd.native.parts.folder(ctx.cache)` (`$MK_PARTS`, else the project's `.mk/cache/parts`); `--parts` names
  the folder for a stage proof. A part that misses or is stale is made by `mkmmd.native.partmaker.Maker` (one Blender,
  started on the first miss, closed at the end); a stage proof has none (`sc.part` refuses, naming the part).
- `mkr-rig`: the binary beside the library `mkmmd.native.rig` loads (`MK_RIG_LIB`, else the repository's
  `mkr/target/release/`): one build of both.
- What the bake's assembler still borrows from a Blender bake (`mkmmd.native.bake.BORROWED`) comes from
  MK_NATIVE_BORROW=<a Blender bake of the same scene>; without it the bake stage fails naming what is borrowed.
- Not native: the build stamp (`mk build --native` always builds), the cameras and looks made again on the saved
  scene (`mk build` on a .blend), the reads record.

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
    """`bpy` raising on every attribute, `mathutils` as xf's classes (only when Blender's own are not there)."""
    if "bpy" not in sys.modules:
        class _Bpy(types.ModuleType):
            def __getattr__(self, k):
                if k.startswith("__"):
                    raise AttributeError(k)
                raise BlenderTouched(f"bpy.{k} reached outside Blender (a stage not ported to mkmmd.scn)")
        sys.modules["bpy"] = _Bpy("bpy")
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


def _save(ctx, st):
    """The scene file where the .blend would go (`scene_path`), on frame0 as Blender's save leaves it."""
    out = ctx.path(ctx.out)
    for p in ctx.props.values():               # checks resolve {type = "prop", prop = name} and read use points
        p.root["mk_colliders"] = json.dumps(p.colliders)
        p.root["mk_use"] = json.dumps(p.card.get("use", {}))
    for check in ctx.before_save:
        check()
    path = scene_path(out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc = ctx.sc
    sc.m._doc["file"] = out                    # the scene as saved to `out` (Blender's dump names the .blend)
    sc.goto(ctx.frame0)
    sc.save(path)
    return {"out": path}


def _bake(ctx, st):
    """The bake folder (`bake_path`) by the native assembler from the saved scene file and the parts merged; the
    clip search's keys on the cameras; the scene file saved again."""
    from . import bake as NB
    out = ctx.path(ctx.out)
    scene = scene_path(out)
    if not os.path.isdir(scene):
        raise RuntimeError(f"bake: no scene file at {scene} (the save stage writes it)")
    merged = list(getattr(ctx, "merged", None) or ctx.sc.merged)
    borrow = os.environ.get("MK_NATIVE_BORROW") or None
    rep = NB.assemble(scene, [f for f, _ in merged], bake_path(out), project=ctx.root, borrow=borrow,
                      maps=[m for _, m in merged], clip=ctx.clip == "bake", rig_bin=rig_bin(), log=ctx.log)
    if rep.get("clip"):
        with open(rep["clip"], encoding="utf-8") as fh:
            clip = json.load(fh)
        sc = ctx.sc
        for k in clip["keys"]:
            coll, name = k["owner"]
            sc.key(getattr(sc, coll)[name], k["path"], k["index"], k["frames"], k["values"], interp=k["interp"])
        rep["clip_report"] = clip.get("report")
        sc.save(scene)
    rep.pop("handed", None)
    return {"out": bake_path(out), **{k: rep[k] for k in ("times", "borrowed", "counts", "sizes", "clip_report",
                                                           "missing_objects") if k in rep}}


DO = {"clip": _clip, "save": _save, "bake": _bake}


def _dump(ctx, st, rep, root):
    """MK_STAGE_DUMPS: the scene file after stage `st` and its line in stages.jsonl (stagedump.after's)."""
    from ..blender.build import STAGES
    t0 = time.perf_counter()
    if os.environ.get("MK_STAGE_DUMPS_SCENES", "1") != "0":
        ctx.sc.save(os.path.join(root, f"{STAGES.index(st):02d}_{st}"))
    else:
        os.makedirs(root, exist_ok=True)
    line = {"stage": st, "seconds": rep.get("seconds"), "dump": round(time.perf_counter() - t0, 2),
            "report": sorted(k for k in rep if k != "seconds"), "project": ctx.root, "mkmmd": PKG, "native": True}
    with open(os.path.join(root, "stages.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def run(ctx, stages, dumps=None, raise_failure=False):
    """The `stages` asked for, in STAGES' order, on `ctx`: ({stage: its report with `seconds`}, None or the failure
    {stage, error, traceback}). `dumps`: MK_STAGE_DUMPS's folder (after each stage that finished). `raise_failure`:
    a stage's exception propagates (the stage proofs' traceback) instead."""
    from ..blender.build import STAGES
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"no stage {unknown[0]!r} (the stages: {' '.join(STAGES)})")
    report = {}
    for st in STAGES:
        if st not in stages:
            continue
        t0 = time.perf_counter()
        try:
            rep = DO.get(st, _module_stage)(ctx, st) or {}
        except Exception as e:  # noqa: BLE001  (any stage's failure: the build reports it, naming the stage)
            if raise_failure:
                raise
            return report, {"stage": st, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        rep["seconds"] = round(time.perf_counter() - t0, 2)
        report[st] = rep
        if dumps:
            _dump(ctx, st, rep, dumps)
        ctx.log(st, "done")
    return report, None


def _started(sc):
    """START as Blender's build has it: its `file` the start file mk keeps (`mkmmd.bridge.empty_blend`)."""
    from .. import config as CFG
    sc.m._doc["file"] = str(CFG.cache_dir() / "empty.blend")


def build(job):
    """`mk build --native`: the job `mk build` gives Blender ({project, config, args}: stages, out, cache, ...) built in
    this process from START: Blender's build report ({stages, log, frames, frame0}) with `parts` (the part maker's
    record) and, when a stage failed, `failed` {stage, error}."""
    blender_stubs()
    from . import partmaker
    from .scn_native import Scene
    sc = Scene.read(START)
    _started(sc)
    ctx = new_ctx(job, sc)
    stages = list(job["args"].get("stages") or ctx.stages)
    ctx.part_maker = partmaker.Maker(ctx)
    try:
        failed = None
        if "breathe" in stages and not ctx.probe:      # the other palette's build beside this one (breathe.py)
            from ..blender.build import breathe
            try:
                breathe.start(ctx)
            except Exception as e:  # noqa: BLE001  (the breathe stage's failure, as on Blender's side)
                failed = {"stage": "breathe", "error": f"{type(e).__name__}: {e} (starting its probe)",
                          "traceback": traceback.format_exc()}
        report, failed = ({}, failed) if failed else run(ctx, stages, os.environ.get("MK_STAGE_DUMPS"))
    finally:
        ctx.part_maker.close()
    return _result(ctx, report, failed, parts=ctx.part_maker.stats)


def bake_again(project_dir, scene, out, cache):
    """`mk build --native --bake`: the saved scene file `scene` baked again (the bake stage alone, as `mk build
    --bake`: the clip keys the scene holds), with the context a stage proof has (the parts merged, by `context`)."""
    from .scn_native import Scene
    sc = Scene.read(scene)
    ctx = context(project_dir, sc, args={"out": out, "cache": cache, "stages": ["bake"]})
    return _result(ctx, *run(ctx, ["bake"]))


def _result(ctx, report, failed, **more):
    """Blender's build report ({stages, log, frames, frame0}), `native`, `more`, and `failed` {stage, error} (its
    traceback to stderr)."""
    res = {"stages": report, "log": ctx.log_lines, "frames": [ctx.start, ctx.end], "frame0": ctx.frame0,
           "native": True, **more}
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


def context(project_dir, sc, parts=None, args=None, config_=None):
    """The build's context for `sc` (a scn_native.Scene read from a build's scene file) and the project in
    `project_dir`, with what the stages before left (module docstring): the cast, the props, the parts merged (for
    the bake) and their mesh dumps."""
    blender_stubs()
    from ..blender.build import cast as CAST
    from ..blender.build import props as PROPS
    from ..blender.build import sets as SETS
    from ..core import propcard as PC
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
            if json.dumps(part.get("table"), sort_keys=True) != json.dumps(spec, sort_keys=True):
                raise ValueError(f"prop {name!r}: its part was made from another table: its card is not this build's")
            if got is not None:
                root, card = got
            else:                                        # a part made before `returns`: its card as dumped
                root, card = obs[name], PC.merge_extra(part["card"], spec.get("card_extra"))
            ctx.props[name] = PROPS.held(name, root, card, measured=part.get("measure"))
    ctx.merged = merged
    return ctx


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
    ap.add_argument("--out", dest="blend",
                    help="the build's .blend path for save and bake (default: OUT.blend: OUT.scene, OUT.bake)")
    a = ap.parse_args(argv)
    from .scn_native import Scene
    stages = _stages(a.stage)
    t0 = time.perf_counter()
    sc = Scene.read(START if a.scene == "-" else a.scene)
    if a.scene == "-":
        _started(sc)
    t1 = time.perf_counter()
    blend = os.path.abspath(a.blend or os.path.normpath(a.out) + ".blend")
    ctx = context(a.project, sc, a.parts, args={"out": blend})
    t2 = time.perf_counter()
    report, _ = run(ctx, stages, a.dumps or os.environ.get("MK_STAGE_DUMPS"), raise_failure=True)
    t3 = time.perf_counter()
    sc.save(a.out)
    t4 = time.perf_counter()
    one = len(stages) == 1
    secs = {st: r.pop("seconds") for st, r in report.items()}
    out = {"stage": stages[0] if one else stages, "report": report[stages[0]] if one else report,
           "seconds": {"read": t1 - t0, "context": t2 - t1, "stage": secs[stages[0]] if one else secs,
                       "stages": t3 - t2, "save": t4 - t3},
           "sample": sc.times, "sync": sc.sync.times,
           "unsettled": {" ".join(k): v for k, v in sc.sync.unsettled.items()}}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
