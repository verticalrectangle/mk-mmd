"""mk build: assemble the project's scene from mk.toml (docs/design.md: Building)."""
import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

from .. import bridge
from .. import config as CFG
from .. import memory as MEM
from ..core import buildstamp as BS
from .common import add_project_arg, emit, get_project, UsageError

STAGES = ["scene", "sets", "props", "vehicles", "cast", "pose", "motion", "flight", "perform", "ribbons", "shots", "lights",
          "text", "keys", "breathe", "sim", "folds", "cloth", "stepped", "marionette", "wire", "yarn", "clip", "save",
          "bake"]
BUILDING = STAGES[:-3]                     # what --until names; clip, save and bake follow
PEAK_FILE = "build_memory.json"            # in the project's cache: the last build's peak (one Blender's resident memory)
MARGIN = 2e9                               # bytes to spare beyond two Blenders at that peak
BACKENDS = ("auto", "native", "blender")   # the user config's `build` (MK_BUILD), without --native / --blender:
#                                            native unless the native side refuses the project or is not built
#                                            (`_native`), then Blender; native, a refused stage failing the build;
#                                            Blender

HELP = """Build the project's scene from mk.toml and save it beside [project] blend.

Without --native or --blender the build is native (in this process, no Blender: it saves the scene file
<blend minus .blend>.scene/ and the bake) unless the native side refuses something the project asks for or is not
built here; then one line says why and Blender builds it (one Blender session, the .blend and the bake). `build` in
the user config (MK_BUILD) chooses otherwise: "auto" (this), "native", "blender". mk check, mk q, mk grip, mk render
and mk look read either build; what only Blender can do with a scene (a Blender render engine, mk serve) asks for
`mk build --blender`.

Stages, in order: """ + " ".join(STAGES) + """. Each reads its own sections of mk.toml:
  scene     [scene], [[output]]       fps, frame range with the pre-roll before frame0, render size
  sets      [[set]]                   library sets: sky, roads, rooms
  props     [[prop]], [[scatter]]     library, card-file and PMX props, placement rules, use points, colliders
  vehicles  [[vehicle]]               props driving along a set's path
  cast      [[cast]]                  models imported (no Bullet), named, placed; group/material morphs bound
  pose      [pose.<cast>], [[move.<cast>]]   sitting or standing, feet, arm IK, grips, worn props, named moves
  motion    [[motion.<cast>]]         VMD motions on NLA strips
  flight    [[flight]]                props flown relative to a target (a bone, a point): hung on it, its moves keyed
                                      as offsets, so perform's gaze finds them
  perform   [perform.<cast>]          gaze, blinks, breathing, sway, lip sync, strumming
  ribbons   [[ribbon]]                3D paint strokes (crayon, toothpaste, neon) drawn on in the scene, kept clear of
                                      the cast's bodies
  shots     [[shot]], [[transition]], [[insert]], [[glitch]], [vector], [[ring]], [[freeze]], [[medium]]   cameras, cut,
                                      looks, medium shifts
  lights    [[light]], [look]         lights in palette colours, colour management
  text      [[text]]                  type on surfaces, lyric type, handwriting, screen type
  keys      [[key]]                   keys on set, prop and object properties
  breathe   [look] breathe            every colour the build took from the palette driven between it and the other
                                      palette over clip time (a probe Blender builds the stages above with that palette:
                                      beside the build when the memory holds both, else first)
  sim       [sim.<cast>]              hair, ears, tails, skirts solved outside Blender and baked to keys
  folds     [folds.<cast>]            fold shapes a joint angle drives (rig.json folds), keyed from the final pose
  cloth     [cloth.<cast>]            garments' cloth copies (rig.json cloth) simulated with Blender's cloth, cached
  stepped   [[stepped]]               the cast on twos: poses held 1 / fps s at a time, the cameras on every frame
  wire      [[flight]]                the flown props baked where their targets ended up (lag, heading, bank, perches)
                                      and their wires drawn from the hand, kept out of the target
  yarn      [[yarn]]                  a thread of yarn between two figures: tied in a bow, wound on a ball it pays out
                                      from, sagging, snapping taut and jerking on its times, on the set's steps
  clip                                every shot camera starts at half the depth of the nearest geometry it sees, on
                                      every frame (fine depth: what a model hides behind the skin stays hidden)
  save                                the .blend
  bake                                <blend>.bake/: the clip for the site's scene viewer and mk's renderers
                                      (docs/design.md: The bake), every frame's bones, morphs, objects, visibility and
                                      shot cameras, the meshes, and the lit scene mkr draws (lights, materials, view LUT)
Solvers (secondary motion, grips) run outside Blender and are cached in <project>/.mk/cache by a hash of their
inputs, so a rebuild after a small change is quick. A build whose job, files read and code are all as they were, and
whose .blend and bake are untouched, is not run again: it answers the last build's report with "unchanged" (--force
builds anyway). A change to some shots' cameras alone (a lens, a move, a cut's time) is made on the saved scene: those
cameras, their clip ranges and their rows of the bake, the report's "cameras" says which. So is a change to a look
alone ([vector], [[medium]], a shot's look keys: style, cutout, ...): the looks and bake.json's records of them, the
report's "looks" says which tables. Prints the per-stage report
and the build log as JSON; WARNING lines in the log are worth reading (a hand short of its goal, a prop over its form
limit, a pattern matching nothing).

Examples:
  mk build                         # everything, natively where the native side takes the project
  mk build --until pose --out build/pose_test.blend
  mk build --skip sim              # no secondary motion (fast look at poses and performance)
  mk build --bake                  # bake the saved scene again (after an mk upgrade), without building it
  mk build --blender               # in Blender (the reference): the .blend, for what draws or opens it in Blender
  mk build --native                # natively or not at all: a stage the native side refuses fails the build
"""


def add(sub):
    p = sub.add_parser("build", help="build the scene from mk.toml", description=HELP,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--until", choices=BUILDING, help="stop after this stage (then clip, save and bake)")
    p.add_argument("--skip", action="append", default=[], choices=BUILDING + ["clip", "bake"],
                   help="skip a stage (repeatable); later stages need what sets, props and cast make")
    p.add_argument("--bake", action="store_true", help="only bake the saved scene ([project] blend or --out) again")
    p.add_argument("--baker", choices=("native", "blender"), default="native",
                   help="who writes the bake: native (default: a capture of the built scene, then the native assembler "
                        "and mkr-rig; Blender's walk when it refuses the scene) or blender (Blender's own frame walk, "
                        "the reference)")
    p.add_argument("--out", help="where to save (default: [project] blend)")
    p.add_argument("--force", action="store_true", help="build even when nothing it reads changed since the last build")
    p.add_argument("--native", action="store_true",
                   help="build in this process on the native scene, no Blender (mkmmd.native.build): the scene file "
                        "<blend minus .blend>.scene/ instead of the .blend; with stamps on (the default; "
                        "native_stamps = false in the user config, or MK_NATIVE_STAMPS=0, turns them off) a stage "
                        "whose reads did not change since the last native build is restored, not run, and a change "
                        "to some shots' cameras or to a look alone "
                        "is made on the saved build as Blender's backend makes it (the report's \"stamps\" says which "
                        "ran and why, \"cameras\" or \"looks\" what was made again; --force runs every stage); a "
                        "stage the native side refuses fails the build")
    p.add_argument("--verify-stamps", action="store_true",
                   help="--native: after the build (stamps restored, a short path taken or not), build the project "
                        "whole (no stamps) into a scratch out and compare it with what this build left (scene file at "
                        "tolerance 0, bakediff at 0, the files beside it): the report's \"verify_stamps\"; exit 1 "
                        "when they differ")
    p.add_argument("--blender", action="store_true",
                   help="build in Blender (the reference backend): saves the .blend")
    add_project_arg(p)
    p.set_defaults(func=run)


def run(args):
    proj = get_project(args, required=True)
    out = args.out or (str(proj.blend) if proj.blend else None)
    if not out:
        raise UsageError("set [project] blend in mk.toml or pass --out")
    if args.native and args.blender:
        raise UsageError("--native or --blender, not both")
    backend = "native" if args.native else "blender" if args.blender else CFG.load()["build"]
    if backend not in BACKENDS:
        raise UsageError(f"build in the user config (or MK_BUILD) is one of {', '.join(BACKENDS)}: not {backend!r}")
    if backend != "blender":
        res = _native(args, proj, out, auto=backend == "auto")
        if res is not None:
            return res
    if args.bake:
        if not Path(out).is_file():
            raise UsageError(f"no saved scene at {out}: run mk build first")
        stages, blend = ["bake"], out
    else:
        stages = STAGES[:STAGES.index(args.until) + 1] + ["clip", "save", "bake"] if args.until else list(STAGES)
        stages, blend = [s for s in stages if s not in args.skip], None
    t0 = time.time()
    cache = str(proj.mk_dir / "cache")
    job = {"stages": stages, "out": out, "cache": cache, "baker": args.baker}
    stamp = key = None
    if not args.bake:                      # --bake bakes again whatever the stamp says
        stamp, key = BS.path(cache, out), _job_key(proj, job)
        job["samples"] = str(stamp.with_suffix(".shots.json"))   # what the shots stage read (BS.cameras)
        last = None if args.force else BS.check(stamp, key, out, proj.to_job())
        if last is not None:
            last["unchanged"] = {"built": last.get("seconds"), "stamp": str(stamp)}
            last["seconds"] = round(time.time() - t0, 2)
            emit(last)
            return 0
        redo = None if args.force else BS.cameras(stamp, key, out, proj.to_job())
        relook = None if args.force or redo is not None else BS.looks(stamp, key, out, proj.to_job())
        alone = None if args.force or redo is not None or relook is not None else \
            BS.member(stamp, key, out, proj.to_job())
        if alone is not None:              # every stage runs, the bake for what that member reaches (build/partial.py)
            job["member"] = alone["member"]
        BS.forget(stamp)
        if redo is not None:
            res = _cameras(proj, out, dict(job, shots=redo["shots"], samples=redo["samples"], reach=redo["reach"]),
                           stamp, key, redo, t0)
            if res is not None:
                emit(res)
                return 0
        if relook is not None:
            res = _looks(proj, out, dict(job, owned=relook["owned"]), stamp, key, relook, t0)
            if res is not None:
                emit(res)
                return 0
    memory = {}
    if "breathe" in stages and (proj.data.get("look") or {}).get("breathe"):
        peak, avail = _peak(proj), MEM.available()
        if _beside(peak, avail):
            memory["probe"] = "beside"
        else:                              # the probe builds first, so the two Blenders never hold memory at once
            memory["probe"] = "first"
            job["probe_ready"] = _probe_first(proj, stages, cache)
    try:
        res = bridge.run("build", job, blend=blend, project=proj, timeout=3600 * 3)
    finally:
        ready = job.get("probe_ready")
        if ready and not os.environ.get("MK_KEEP_JOBS"):   # the build's breathe stage removes it, unless it failed first
            shutil.rmtree(ready["folder"], ignore_errors=True)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024     # the biggest Blender of the run
    _record(proj, peak)
    res["memory"] = {"peak_gb": round(peak / 1e9, 1), **memory}
    res["seconds"] = round(time.time() - t0, 1)
    if job.get("member"):
        res["member"] = {"name": job["member"], **((res.get("stages") or {}).get("bake") or {}).get("partial", {})}
    reads = res.pop("reads", None)
    if stamp is not None and reads is not None:
        changed = BS.record(stamp, key, reads, out, [cache, str(CFG.cache_dir() / "jobs")], res, proj.to_job())
        if changed:                        # the next build runs again: say why
            res["stamp"] = f"not kept: {changed} changed while the build ran"
    emit(res)
    return 0


def _native(args, proj, out, auto=False):
    """The native build (mkmmd.native.build): the same job, stages and report as Blender's build, built in this
    process; exit 1 when a stage failed (the report's `failed` names it and why). `auto`: None, after ONE line on stderr
    saying why, when the project is Blender's to build: a stage's `native_refuses` answers from the tables before
    anything is built, or a stage refuses while building (then Blender builds it from the start); `--bake` rebakes
    natively only a scene the native build saved last (NB.last_build)."""
    from ..native import build as NB
    t0 = time.time()
    cache = str(proj.mk_dir / "cache")
    blend = out if os.path.isabs(out) else str(proj.root / out)
    if args.bake:                          # the saved scene file baked again
        last = NB.last_build(blend)
        if last is None or last[0] != "native":
            if auto:
                return None
            raise UsageError(f"no saved scene file at {NB.scene_path(blend)}: run mk build --native first")
        res = NB.bake_again(proj.root, last[1], out, cache)
    else:
        stages = STAGES[:STAGES.index(args.until) + 1] + ["clip", "save", "bake"] if args.until else list(STAGES)
        stages = [s for s in stages if s not in args.skip]
        job = {"project": proj.to_job(), "config": NB.config(), "args": {"stages": stages, "out": out, "cache": cache}}
        if auto:
            why = NB.unready()
            if why is not None:
                print(f"mk build: Blender builds this project: the native build is not built here: {why}",
                      file=sys.stderr)
                return None
            why = NB.refusal(job)
            if why is not None:
                print(f"mk build: Blender builds this project: native refuses {why[0]}: {why[1]}", file=sys.stderr)
                return None
        if args.verify_stamps:             # each keep this build makes restored at once and compared (stamps)
            os.environ.setdefault("MK_NATIVE_KEEP", "check")
        res = NB.build(job, project=proj, force=args.force)
        if auto and res.get("failed", {}).get("refusal"):
            print(f"mk build: Blender builds this project: native refused {res['failed']['stage']}: "
                  f"{res['failed']['error']} (after {round(time.time() - t0, 1)} s)", file=sys.stderr)
            return None
    if args.verify_stamps and not args.bake and "failed" not in res:
        from ..native import stamps as ST
        res["verify_stamps"] = ST.verify(str(proj.root), blend, cache, NB.rig_bin(), res)
    res["seconds"] = round(time.time() - t0, 1)
    emit(res)
    if "failed" in res:
        print(f"mk build --native: stage {res['failed']['stage']} failed: {res['failed']['error']}", file=sys.stderr)
        return 1
    if "verify_stamps" in res and not res["verify_stamps"]["same"]:
        print(f"mk build --native: the whole build differs from the stamped one: {res['verify_stamps']}",
              file=sys.stderr)
        return 1
    return 0


def _cameras(proj, out, job, stamp, key, redo, t0):
    """The cameras of the shots `redo` names (mkmmd.core.buildstamp.cameras) made again on the scene the last build
    saved (mkmmd.blender.build.recamera, given the build's `job` with those shots and what it kept), its stamp kept
    for the new mk.toml: the last build's report with what was made again (`cameras`). None when that cannot be done:
    the build then runs whole."""
    try:
        got = bridge.run("build_camera", job, blend=out, project=proj, timeout=3600)
    except bridge.BlenderError as e:
        print(f"mk build: the cameras could not be made again on the saved scene ({e}); building it whole",
              file=sys.stderr)
        return None
    if "refused" in got:
        print(f"mk build: {got['refused']}; building it whole", file=sys.stderr)
        return None
    res = redo["result"]
    res.pop("looks", None)
    (res.setdefault("stages", {}).setdefault("shots", {})).update(got["stages"]["shots"])
    res["cameras"] = {"shots": redo["shots"], "made": got["cameras"], "seconds": got["seconds"],
                      **{k: got["stages"][k] for k in ("clip", "bake") if k in got["stages"]}}
    res["log"] = got["log"]
    res["seconds"] = round(time.time() - t0, 1)
    changed = BS.record(stamp, key, BS.carry(redo["doc"], got["reads"]), out,
                        [job["cache"], str(CFG.cache_dir() / "jobs")], res, proj.to_job())
    if changed:
        res["stamp"] = f"not kept: {changed} changed while the cameras were made"
    return res


def _looks(proj, out, job, stamp, key, redo, t0):
    """The looks (mkmmd.core.buildstamp.looks: only tables of a look changed) made again on the scene the last build
    saved (mkmmd.blender.build.relook, given the build's `job` with what its shots stage found of the cast's
    materials), its stamp kept for the new mk.toml: the last build's report with the shots stage's made again and
    `looks`. None when that cannot be done: the build then runs whole."""
    try:
        got = bridge.run("build_look", job, blend=out, project=proj, timeout=3600)
    except bridge.BlenderError as e:
        print(f"mk build: the looks could not be made again on the saved scene ({e}); building it whole",
              file=sys.stderr)
        return None
    if "refused" in got:
        print(f"mk build: {got['refused']}; building it whole", file=sys.stderr)
        return None
    res = redo["result"]
    res.pop("cameras", None)
    res.setdefault("stages", {})["shots"] = dict(got["stages"]["shots"],
                                                 seconds=(res["stages"].get("shots") or {}).get("seconds"))
    res["looks"] = {"tables": redo["tables"], "seconds": got["seconds"],
                    **({"bake": got["stages"]["bake"]} if "bake" in got["stages"] else {})}
    res["log"] = got["log"]
    res["seconds"] = round(time.time() - t0, 1)
    changed = BS.record(stamp, key, BS.carry(redo["doc"], got["reads"]), out,
                        [job["cache"], str(CFG.cache_dir() / "jobs")], res, proj.to_job())
    if changed:
        res["stamp"] = f"not kept: {changed} changed while the looks were made"
    return res


def _job_key(proj, job):
    """The hash of what the build's Blender is given (mkmmd.bridge.run) but mk.toml's tables (the stamp keeps those the
    build read: mkmmd.core.buildstamp.tables): the project as it gets it, the stages and paths, the configuration, the
    Blender binary (its size and mtime) and the solvers' Python."""
    cfg = CFG.load()
    project = {k: v for k, v in proj.to_job().items() if k != "data"}
    return BS.job_key({"version": BS.VERSION, "args": job, "project": project,
                       "config": {k: cfg.get(k) for k in ("blender", "mmd_addon", "assets")},
                       "blender": BS.file_stamp(os.path.realpath(os.path.expanduser(str(cfg["blender"])))),
                       "python": [sys.executable, sys.version]})


def _peak(proj):
    """The last build's peak (bytes of one Blender's resident memory), or None."""
    try:
        return float(json.loads((proj.mk_dir / "cache" / PEAK_FILE).read_text(encoding="utf-8"))["peak"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _record(proj, peak):
    path = proj.mk_dir / "cache" / PEAK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"peak": peak, "at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


def _beside(peak, avail):
    """Whether the breathe probe may build beside the build: the memory available now holds two Blenders at the last
    build's peak with MARGIN to spare. Without a record (or a reading) it may not: the probe builds first."""
    return peak is not None and avail is not None and avail >= 2 * peak + MARGIN


def _probe_first(proj, stages, cache):
    """The breathe probe built now, before the build: the stages before `breathe` with the other palette, saved in the
    project's cache, where the build's breathe stage takes it (build/breathe.py: Ready)."""
    folder = Path(cache) / "breathe" / f"{time.strftime('%Y%m%d-%H%M%S')}-first"
    folder.mkdir(parents=True, exist_ok=True)
    blend = folder / "probe.blend"
    probe_stages = [s for s in STAGES[:STAGES.index("breathe")] if s in stages]
    t0 = time.time()
    try:
        bridge.run("build", {"stages": probe_stages, "cache": cache, "probe": str(blend)}, project=proj,
                   timeout=3600 * 3)
    except bridge.BlenderError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {"folder": str(folder), "blend": str(blend), "stages": probe_stages, "seconds": round(time.time() - t0, 1)}
