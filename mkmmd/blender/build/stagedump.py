"""stagedump: the scene file after every stage of a build, for proving a port of the stages (docs/native_build.md: Layer 3).

With MK_STAGE_DUMPS=DIR in the environment of `mk build`, the build writes the scene file of the scene as each stage
leaves it (mkmmd.blender.scene_dump) into DIR/<nn>_<stage>/ (nn: the stage's place in STAGES), and a line a stage
into DIR/stages.jsonl: {stage, seconds (the stage's own, as the build reports it), dump (seconds the dump took),
report (the keys of the stage's report but `seconds`: what it did), project (the project's folder), mkmmd (the package
Blender ran)}. MK_STAGE_DUMPS_SCENES=0 writes the lines only (a survey of which stages a test suite's builds run).
MK_STAGE_DUMPER=FILE takes the dump from that scene_dump.py instead of this package's (the bed pins the dumper its
golden was written with, so a change to the dump is not taken for a change to the build).
Without MK_STAGE_DUMPS the build does not import this module. A breathe probe (a second Blender building the stages
before `breathe` with the other palette) writes nothing."""
import importlib.util
import json
import os
import time

from .. import scene_dump
from . import STAGES

_DUMPER = {}


def dumper():
    """The scene_dump module: MK_STAGE_DUMPER's file, else the package's own."""
    path = os.environ.get("MK_STAGE_DUMPER")
    if not path:
        return scene_dump
    if path not in _DUMPER:
        spec = importlib.util.spec_from_file_location("mk_stage_dumper", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DUMPER[path] = mod
    return _DUMPER[path]


def after(ctx, st, rep):
    """After stage `st` (its report `rep`): the scene file."""
    root = os.environ.get("MK_STAGE_DUMPS")
    if not root or ctx.probe:
        return
    t0 = time.time()
    if os.environ.get("MK_STAGE_DUMPS_SCENES", "1") != "0":
        dumper().dump(os.path.join(root, f"{STAGES.index(st):02d}_{st}"))
    else:
        os.makedirs(root, exist_ok=True)
    line = {"stage": st, "seconds": rep.get("seconds"), "dump": round(time.time() - t0, 2),
            "report": sorted(k for k in rep if k != "seconds"), "project": ctx.root,
            "mkmmd": os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}
    with open(os.path.join(root, "stages.jsonl"), "a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
