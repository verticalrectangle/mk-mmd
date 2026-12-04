"""mk q: ask any question about a scene, over frames."""
import argparse
import math

from ..native import checks as NC
from .common import add_project_arg, emit, get_project, parse_frames, UsageError

HELP = """Evaluate a Python expression in a scene on frames and print the values (vectors print as lists). The same
expression language is used by check arguments (`a`, `b`, `points`), mk look --target and the `anchor` / `center` of
transitions and inserts.

The scene: the given .blend or scene file (a native build's `build/<name>.scene/`), else the project's last build: its
scene file when the last build was native (`mk build --native`: read in this process, no Blender), its .blend
otherwise. The expression is evaluated once over all the frames where its form allows (bones' and objects' places,
distances, screen positions), else frame by frame.

Names available in EXPR:
  bone(NAME[, armature])  world-space view of a posed bone: .head .tail .center .dir .length .matrix .quat .local_quat
                          NAME is a Blender name, a semantic name (head, wrist.R, index2.L) or a PMX name (右手首)
  obj(NAME)               world-space view of an object: .loc .matrix .quat .euler .dims .bbox .visible
  morph(NAME[, armature]) shape-key value on the model's meshes
  cam()                   the active camera (an obj view); screen(point[, camera]) -> (x, y, depth): x, y in 0..1 of the
                          frame from its bottom left, depth in metres in front of the camera
  dist(a, b), angle(a, b) helpers (metres; degrees)
  arm(NAME), scene, bpy, np, math, Vector, fps, frame0     (bpy: in Blender only)
  frame, t                the frame being evaluated and its clip seconds (t is None without a project)

Examples:
  mk q build/scene.blend 'bone("head").head' --frames 181:280
  mk q 'dist(bone("index_tip.R").head, obj("Pen").loc)' --frames all --summary
  mk q build/scene.blend --list bones
"""


def add(sub):
    p = sub.add_parser("q", help="evaluate an expression over frames", description=HELP,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("args", nargs="*", metavar="[SCENE] EXPR", help="an optional scene, a .blend or a scene file "
                   "(default: the project's last build) and one quoted expression")
    p.add_argument("--frames", help="frame spec: 181:280, 181:280:5, 100,140,200, t=1.5:3.0 (clip seconds), all "
                   "(default: the project's frame0; without a project the scene's first frame)")
    p.add_argument("--list", metavar="KIND",
                   help="list names instead: armatures bones semantic morphs cameras markers collections actions "
                        "objects materials")
    p.add_argument("--armature", help="which armature `bone()` uses when the scene has several")
    p.add_argument("--summary", action="store_true", help="print min/max/mean instead of every value")
    add_project_arg(p)
    p.set_defaults(func=run)


def run(args):
    proj = get_project(args)
    pos = list(args.args)
    blend_arg = pos.pop(0) if pos and (pos[0].endswith(".blend") or NC.is_scene_file(pos[0])) else None
    blend = NC.scene_for(blend_arg, proj)
    if blend is None:
        raise UsageError("no scene: pass a .blend or a scene file, or run inside a project whose mk.toml sets "
                         "[project] blend")
    if args.list:
        data = NC.run("list", {"kind": args.list, "armature": args.armature}, blend, proj)
        emit({"scene": str(blend), "kind": args.list, "items": data})
        return 0
    if len(pos) != 1:
        raise UsageError("pass exactly one EXPR (quote it)")
    frames = parse_frames(args.frames, proj, default=None) if args.frames else None
    if frames is None:
        frames = [NC.run("ping", {}, blend)["frame_range"][0]] if proj is None else [proj.frame0]
    data = NC.run("q", {"expr": pos[0], "frames": frames, "armature": args.armature}, blend, proj)
    out = {"scene": str(blend), "expr": pos[0]}
    if args.summary:
        out["summary"] = summarize(data["values"])
        out["frames"] = [frames[0], frames[-1], len(frames)]
    else:
        out["frames"] = data["frames"]
        out["values"] = data["values"]
    emit(out)
    return 0


def summarize(values):
    """min/max/mean of numbers, or of vector lengths (with the per-axis ranges) for vectors."""
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(nums) == len(values) and nums:
        return {"min": min(nums), "max": max(nums), "mean": sum(nums) / len(nums), "n": len(nums)}
    vecs = [v for v in values if isinstance(v, list) and v and all(isinstance(c, (int, float)) for c in v)]
    if len(vecs) == len(values) and vecs:
        n = len(vecs[0])
        lens = [math.sqrt(sum(c * c for c in v)) for v in vecs]
        return {"axis_min": [min(v[i] for v in vecs) for i in range(n)],
                "axis_max": [max(v[i] for v in vecs) for i in range(n)],
                "length_min": min(lens), "length_max": max(lens), "n": len(vecs)}
    return {"n": len(values), "note": "values are not all numbers or vectors"}
