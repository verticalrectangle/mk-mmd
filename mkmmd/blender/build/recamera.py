"""A camera change made on the built scene (docs/design.md: Building). When the last build's stamp holds for everything
but some `[[shot]]` entries that differ only in what makes their cameras (mkmmd.core.buildstamp.cameras), `mk build`
opens the scene that build saved instead of building it again (`run`, the `build_camera` op): those shots' cameras are
made again from what the build's shots stage read of the scene (shots.replay: the stages after shots move what the
cameras read, so nothing is read again), their clip ranges searched on their frames (clip.Clip), their rows of the
bake written (bake.recamera) and the scene saved. The scene and the bake come out as a build of the same mk.toml makes
them, to the bit.

The full build's part (`watch`, `facts`, `record`): what its shots stage read, kept beside its stamp, which targets
and mounts that holds, the cameras a stage after shots changed (`touched`: a [[key]] on one), and what else reads a
shot camera, any of which makes a camera change a full build (`refused`): a target aimed at the camera (a light's
`look = "camera"`), an object that rides one or points at one (a child, a constraint, a modifier), a driver or a node
that reads one (or the scene's camera), a layer's point or a ring centre whose expression may read one
(buildstamp.camera_free), screen type."""
import contextlib
import hashlib
import json
import os
import time

import bpy
import numpy as np

from ...core import buildstamp as BS
from ...core import transition as TR
from ..runtime import CTX
from .. import scope as SCOPE
from . import targets

CAMERA_PATHS = ("lens", "sensor_width", "sensor_height", "sensor_fit", "clip_end", "shift_x", "shift_y", "type",
                "ortho_scale", "dof.use_dof", "dof.aperture_fstop", "dof.focus_distance", "dof.aperture_blades",
                "dof.aperture_rotation", "dof.aperture_ratio", "panorama_type", "fisheye_fov", "fisheye_lens")
OBJECT_PATHS = ("location", "rotation_quaternion", "rotation_euler", "rotation_mode", "scale", "hide_render",
                "hide_viewport")


def _cameras():
    """The shot cameras of the scene's shot table, by name."""
    table = json.loads(bpy.context.scene.get("mk_shots", "[]"))
    return sorted({c for e in table for c in (e.get("cameras") or {}).values() if c in bpy.data.objects})


def _state(ob):
    """A camera as the shots stage left it: its keys (all but the clip stage's clip_start), what is not keyed of its
    settings, its parent, constraints and drivers."""
    h = hashlib.sha256()
    for owner, paths in ((ob, OBJECT_PATHS), (ob.data, CAMERA_PATHS)):
        ad = owner.animation_data
        keyed = set()
        for fc in (ad.action.fcurves if ad is not None and ad.action is not None else ()):
            if owner is ob.data and fc.data_path == "clip_start":
                continue
            keyed.add(fc.data_path)
            kp = fc.keyframe_points
            co = np.empty(2 * len(kp), np.float32)
            kp.foreach_get("co", co)
            mode = np.empty(len(kp), np.int32)
            kp.foreach_get("interpolation", mode)
            h.update(f"{fc.data_path}[{fc.array_index}] {fc.extrapolation} {fc.mute}".encode())
            h.update(co.tobytes() + mode.tobytes())
        h.update(repr([str(d.data_path) for d in ad.drivers] if ad is not None else []).encode())
        for p in paths:
            if p in keyed:
                continue
            try:
                v = owner.path_resolve(p)
            except ValueError:                             # not a setting of this kind of camera
                v = None
            h.update(f"{p}={tuple(v) if hasattr(v, '__len__') and not isinstance(v, str) else v!r}".encode())
    h.update(repr((ob.parent.name if ob.parent else None, ob.parent_type, [c.type for c in ob.constraints],
                   [m.type for m in ob.modifiers], ob.data.dof.focus_object.name if ob.data.dof.focus_object else None,
                   ob.data.name)).encode())
    return h.hexdigest()


def watch(ctx):
    """After the shots stage: the cameras as it left them (`facts` finds those a later stage changed)."""
    ctx.camera_states = {c: _state(bpy.data.objects[c]) for c in _cameras()}


def _readers(cams):
    """What in the scene reads a shot camera of `cams`, besides the cameras themselves: an object riding one or pointing
    at one (parent, constraint, modifier, a geometry-nodes input), a driver reading one or the scene's camera, a node
    pointing at one or reading the active camera."""
    obs = {bpy.data.objects[c] for c in cams}
    ids = {o.as_pointer() for o in obs} | {o.data.as_pointer() for o in obs}
    found = []
    for ob in bpy.data.objects:
        if ob in obs:
            continue
        if ob.parent in obs:
            found.append(f"{ob.name} rides {ob.parent.name}")
        structs = list(ob.constraints) + list(ob.modifiers)
        if ob.pose is not None:
            structs += [c for pb in ob.pose.bones for c in pb.constraints]
        for s in structs:
            if any(p in obs for p in SCOPE._pointers(s)):
                found.append(f"{ob.name}: {s.name} points at a shot camera")
        for md in ob.modifiers:
            if md.type == "NODES" and any(isinstance(md[k], bpy.types.ID) and md[k].as_pointer() in ids
                                          for k in md.keys()):
                found.append(f"{ob.name}: {md.name} takes a shot camera")
    for name in dir(bpy.data):
        coll = getattr(bpy.data, name, None)
        if not isinstance(coll, bpy.types.bpy_prop_collection) or name in ("window_managers", "workspaces", "screens"):
            continue
        for idb in coll:
            if not isinstance(idb, bpy.types.ID) or idb.as_pointer() in ids:
                continue
            for owner in (idb, getattr(idb, "node_tree", None), getattr(idb, "shape_keys", None)):
                ad = getattr(owner, "animation_data", None)
                for d in (ad.drivers if ad is not None else ()):
                    if "camera" in d.driver.expression or any(
                            t.id is not None and (t.id.as_pointer() in ids or "camera" in (t.data_path or ""))
                            for v in d.driver.variables for t in v.targets):
                        found.append(f"a driver of {idb.name} ({d.data_path}) reads a camera")
            tree = idb if isinstance(idb, bpy.types.NodeTree) else getattr(idb, "node_tree", None)
            for node in (tree.nodes if tree is not None else ()):
                if node.bl_idname == "GeometryNodeInputActiveCamera":
                    found.append(f"node {node.name} of {tree.name} reads the active camera")
                ob = getattr(node, "object", None)
                if isinstance(ob, bpy.types.Object) and ob in obs:
                    found.append(f"node {node.name} of {tree.name} points at {ob.name}")
                for s in node.inputs:
                    v = getattr(s, "default_value", None)
                    if isinstance(v, bpy.types.ID) and v.as_pointer() in ids:
                        found.append(f"node {node.name} of {tree.name} takes {v.name}")
    return found


def facts(ctx):
    """On the finished scene (the save stage): the cameras a stage after shots changed, and why a camera change could
    not be made on this scene (`refused`)."""
    if getattr(ctx, "camera_states", None) is None:
        return
    cams = _cameras()
    sc = bpy.context.scene
    refused = []
    if targets.CAMERA:
        refused.append("a target names the camera (a light's look)")
    refused += _readers(cams)
    try:
        plan = ctx.cut_plan()
        exprs = [it["expr"] for items in TR.demands(plan).values() for it in items if it["kind"] == "point"] \
            if TR.has_effects(plan) else []
    except TR.TransitionError:
        exprs = []
    names = cams + [bpy.data.objects[c].data.name for c in cams]
    if not all(BS.camera_free(e, names) for e in set(exprs)):
        refused.append("a layer's point may read a camera")
    if (json.loads(sc.get("mk_rings") or "{}")).get("rings"):
        refused.append("rings")
    if any("mk_screen" in o.keys() or "mk_shot" in o.keys() for o in sc.objects):
        refused.append("type placed per shot or over the picture")
    ctx.camera_facts = {"refused": refused, "touched": sorted(
        c for c in cams if ctx.camera_states.get(c) != _state(bpy.data.objects[c]))}


def record(ctx, path):
    """Keep what the shots stage read in `path` (JSON), and where the clip search saw every object (clip.Reach) beside
    it; answer the build's camera record for its stamp (buildstamp.cameras reads it): {samples, reach, points: the
    targets kept, mounts, touched, refused}. None without shots."""
    s = getattr(ctx, "shot_samples", None)
    if s is None or not path or getattr(ctx, "camera_facts", None) is None:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(s.dump(), fh)
    os.replace(tmp, path)
    reach = None
    if ctx.clip_reach is not None:
        reach = os.path.splitext(path)[0] + ".reach.npz"
        tmp = f"{reach}.{os.getpid()}.npz"
        ctx.clip_reach.save(tmp)
        os.replace(tmp, reach)
    return {"samples": path, "reach": reach, "points": sorted(s.points), "mounts": sorted(s.mounts),
            **ctx.camera_facts}


def run(args):
    """The `build_camera` op on the scene the last build saved: the cameras of the shots `args["shots"]` made again
    from `args["samples"]`, their clip ranges (with only what can come into their view evaluated: `args["reach"]`) and
    bake rows, as the build's `args["stages"]` has them, the scene saved. Answers {stages, cameras, log, reads}, or
    {refused: why} (the scene untouched on disk) when a camera reads what the build did not."""
    from . import Ctx, clip as CL, bake as BK, reads as RD, shots as SH
    t0 = time.time()
    RD.start(CTX["project"])
    ctx = Ctx({"project": CTX["project"], "config": CTX["config"], "args": args})
    sc = bpy.context.scene
    with open(args["samples"], encoding="utf-8") as fh:
        kept = json.load(fh)
    seconds, report = {}, {}
    t = time.time()
    RD.stage("shots")
    try:
        report["shots"] = SH.replay(ctx, args["shots"], kept)
    except SH.Missing as e:
        return {"refused": f"the last build's shots stage did not read {e}"}
    seconds["shots"] = round(time.time() - t, 2)
    cams = sorted(c for e in json.loads(sc["mk_shots"]) if e["name"] in args["shots"] for c in e["cameras"].values())
    if "clip" in ctx.stages:
        t = time.time()
        RD.stage("clip")
        clip = CL.Clip(ctx, sc, set(cams))
        obs = [bpy.data.objects[c] for c in cams]
        near = None
        if args.get("reach") and os.path.isfile(args["reach"]):
            with SCOPE.only(obs):
                near = CL.inside(args["reach"], sc, {f: [(bpy.data.objects[c], size) for c, size in got]
                                                     for f, got in clip.live.items()})
        seconds["scope"] = round(time.time() - t, 2)
        with SCOPE.only(obs + [bpy.data.objects[n] for n in near if n in bpy.data.objects]) \
                if near is not None else contextlib.nullcontext():
            clip.run(sc)
        report["clip"] = dict(clip.key(), evaluated=len(near) if near is not None else "all")
        seconds["clip"] = round(time.time() - t, 2)
    blend = bpy.data.filepath
    if "bake" in ctx.stages and os.path.isdir(os.path.splitext(blend)[0] + ".bake"):
        t = time.time()
        RD.stage("bake")
        report["bake"] = BK.recamera(ctx, os.path.splitext(blend)[0] + ".bake", cams)
        seconds["bake"] = round(time.time() - t, 2)
    t = time.time()
    RD.stage("save")
    sc.frame_set(ctx.frame0)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    if "bake" in report:                           # the bake is this scene's: `mk render` draws from a bake that is
        os.utime(os.path.join(os.path.splitext(blend)[0] + ".bake", "bake.json"))   # as new as its scene, saved after
    seconds["save"] = round(time.time() - t, 2)
    seconds["op"] = round(time.time() - t0, 2)
    ctx.log("cameras made again:", ", ".join(cams), seconds)
    return {"stages": report, "cameras": cams, "seconds": seconds, "log": ctx.log_lines, "reads": RD.collect()}
