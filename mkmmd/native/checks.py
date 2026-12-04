"""`mk check` and `mk q` on the scene a build left, Blender's or the native one (docs/native_build.md: "Checks and
questions on a built scene").

`scene_for(arg, project)` picks the scene: an explicit path (a .blend, or a scene file: a folder holding scene.json),
else the project's build by THE rule `mkmmd.native.build.last_build` (the native build's scene file when its record is
newer than the .blend). `run(op, args, scene, project)` answers an op of `mkmmd.blender.ops_core` / `ops_sample`
(`q`, `list`, `sample`, `visibility`): on a .blend through Blender (`bridge.run`, as always), on a scene file in this
process on `mkmmd.native.scn_native` with no Blender (the same functions: they are written on the scene interface).
`mk serve` has no native twin: a scene file is read in a fraction of a second."""
import json
import os
from pathlib import Path

from .. import bridge

_OPEN = {}


def is_scene_file(path):
    """A native scene file: a folder with scene.json."""
    return path is not None and os.path.isfile(os.path.join(str(path), "scene.json"))


def scene_for(arg, project):
    """The scene `mk check` / `mk q` read: `arg` (a .blend or a scene file) when given, else the project's last build
    (`last_build`); a Path, or None when the project has no built scene."""
    if arg:
        return Path(arg).expanduser().resolve()
    if project is None or not project.blend:
        return None
    from .build import last_build
    got = last_build(str(Path(project.blend).expanduser().resolve()))
    return Path(got[1]) if got else Path(project.blend)


def open_scene(path):
    """The native scene of a scene file (kept for the process: one read for a check's sample and its rays), made the
    scene the helpers reach (`scn.use`). Its meshes are the build record's mesh dumps (`build.json`, mkmmd.native.build)."""
    from .. import scn
    from . import scn_native as SN
    key = str(Path(path).resolve())
    if key not in _OPEN:
        rec = os.path.join(key, "build.json")
        meta = json.load(open(rec, encoding="utf-8")) if os.path.isfile(rec) else {}
        _OPEN[key] = SN.Scene.read(key, mesh_dirs=meta.get("mesh_dirs") or {})
    return scn.use(_OPEN[key])


def run(op, args, scene, project=None, timeout=None):
    """Op `op` of the expression namespace or the sample on `scene` (module docstring)."""
    if not is_scene_file(scene):
        return bridge.run(op, args, blend=scene, project=project, timeout=timeout)
    from ..blender import ops_core as OC
    from ..blender import ops_sample as OS
    from ..core import jsonx
    sc = open_scene(scene)
    job = project.to_job() if project is not None else {}
    if op == "q":
        got = OC.query(args, sc, job)
    elif op == "list":
        got = OC.list_names(args, sc)
    elif op == "sample":
        got = OS.sample(args, sc, job)
    elif op == "visibility":
        got = OS.visibility(args, sc, job)
    elif op == "ping":
        s = sc.scene
        got = {"blender": None, "native": True, "file": str(scene), "frame_range": [s.frame_start, s.frame_end],
               "fps": sc.fps, "resolution": [s.render.resolution_x, s.render.resolution_y]}
    else:
        raise ValueError(f"op {op!r} has no native form")
    return json.loads(jsonx.dumps(got, indent=None))      # the values as the bridge hands them over (JSON)
