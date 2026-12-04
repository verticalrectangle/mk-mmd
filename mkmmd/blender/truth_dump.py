"""Blender's own evaluation of a saved scene, frame by frame (docs/native_build.md, "The truth dump").

    bl -b SCENE.blend --python mkmmd/blender/truth_dump.py -- OUTDIR [--frames A:B[:STEP]]

Frames run from A to B inclusive (default: the scene's frame_start to frame_end). OUTDIR gets `truth.json` and raw
little-endian float32 files, each named there with its shape:

- `frames.f32` `[F]`;
- per armature object (the scene's objects in their order) `arm_NNN.f32` `[F, B, 16]`: `pose_bone.matrix` (armature
  space) row-major, bones in the armature's own order (`pose.bones`), their names in `truth.json`;
- `objects_matrix_world.f32` `[F, N, 16]` and `objects_hide_render.f32` `[F, N]` (0 or 1), every object of the
  scene;
- per shape-key datablock users by a scene object `key_NNN.f32` `[F, K]`: its key blocks' values;
- per camera object `cam_NNN.f32` `[F, 6]`: lens, shift_x, shift_y, sensor_width, clip_start, clip_end;
- per curve object `curve_NNN.f32` `[F, P, 4]`: its control points after keyed points and deform modifiers (hooks),
  read with `Object.to_curve(depsgraph, apply_modifiers=True)` on the evaluated object: poly and NURBS points as
  `(x, y, z, w)`; a Bezier point as three rows `(handle_left, 1)`, `(co, 1)`, `(handle_right, 1)`; splines in order;
- `influences.f32` `[F, C]`: every constraint influence (object or pose bone) that an F-curve or driver animates.

After `scene.frame_set` the active depsgraph flushes its results back to the original datablocks (object matrices,
pose channel matrices, every animated and driven property), so object matrices, `hide_render`, bone matrices and key
block values are read from the originals, each with one `foreach_get` over a collection (raw float[4][4] memory is
column-major: transposed in numpy), and go straight into memory-mapped files: memory stays flat whatever the frame
count. Cameras, curves and influences are read from the evaluated objects. `tests/blender/truth_cases.py` checks the
originals against the evaluated objects.
"""

import json
import os
import re
import sys
import time

import bpy
import numpy as np

CAMERA_FIELDS = ["lens", "shift_x", "shift_y", "sensor_width", "clip_start", "clip_end"]
INFLUENCE_PATH = re.compile(r'^(?:pose\.bones\["((?:[^"\\]|\\.)*)"\]\.)?constraints\["((?:[^"\\]|\\.)*)"\]\.influence$')


def parse_args(argv):
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    if not argv:
        raise SystemExit("usage: truth_dump.py -- OUTDIR [--frames A:B[:STEP]]")
    out, frames = argv[0], None
    rest = argv[1:]
    while rest:
        if rest[0] == "--frames" and len(rest) > 1:
            parts = [int(p) for p in rest[1].split(":")]
            frames = range(parts[0], parts[1] + 1, parts[2] if len(parts) > 2 else 1)
            rest = rest[2:]
        else:
            raise SystemExit(f"truth_dump.py: unknown argument {rest[0]!r}")
    return out, frames


def unescape(s):
    return s.replace('\\"', '"').replace("\\\\", "\\")


def animated_influences(obj):
    """(bone or None, constraint name, data path) for each constraint influence an F-curve or a driver animates."""
    ad = obj.animation_data
    if ad is None:
        return []
    paths = []
    if ad.action is not None:
        paths += [fc.data_path for fc in ad.action.fcurves]
    paths += [fc.data_path for fc in ad.drivers]
    for track in ad.nla_tracks:
        for strip in track.strips:
            if strip.action is not None:
                paths += [fc.data_path for fc in strip.action.fcurves]
    found, seen = [], set()
    for p in paths:
        m = INFLUENCE_PATH.match(p)
        if m and p not in seen:
            seen.add(p)
            found.append((unescape(m.group(1)) if m.group(1) is not None else None, unescape(m.group(2)), p))
    return found


def curve_points(curve):
    rows = []
    for spline in curve.splines:
        if spline.type == "BEZIER":
            for bp in spline.bezier_points:
                rows += [(*bp.handle_left, 1.0), (*bp.co, 1.0), (*bp.handle_right, 1.0)]
        else:
            for p in spline.points:
                rows.append(tuple(p.co))
    return np.asarray(rows, dtype=np.float32).reshape(-1, 4)


def main():
    out, frames = parse_args(sys.argv)
    scene = bpy.context.scene
    if frames is None:
        frames = range(scene.frame_start, scene.frame_end + 1, scene.frame_step)
    frames = list(frames)
    F = len(frames)
    os.makedirs(out, exist_ok=True)
    files = {}

    def array(name, shape):
        if F * int(np.prod(shape)) == 0:  # numpy cannot map an empty file: write it empty, fill a throwaway array
            open(os.path.join(out, name), "wb").close()
            mm = np.zeros((F, *shape), dtype="<f4")
        else:
            mm = np.memmap(os.path.join(out, name), dtype="<f4", mode="w+", shape=(F, *shape))
        files[name] = mm
        return {"file": name, "shape": [F, *shape]}

    objects = list(scene.objects)
    names = [o.name for o in objects]
    N = len(objects)
    doc = {"version": 1, "scene": scene.name, "blender": bpy.app.version_string}
    doc["frames"] = {"file": "frames.f32", "shape": [F]}
    np.asarray(frames, dtype="<f4").tofile(os.path.join(out, "frames.f32"))
    doc["objects"] = {
        "names": names,
        "matrix_world": array("objects_matrix_world.f32", (N, 16)),
        "hide_render": array("objects_hide_render.f32", (N,)),
    }

    # Evaluate once first: an armature's pose exists only once it has been evaluated.
    scene.frame_set(frames[0])
    dg = bpy.context.evaluated_depsgraph_get()
    armatures = [o for o in objects if o.type == "ARMATURE"]
    doc["armatures"] = []
    for i, o in enumerate(armatures):
        bones = [pb.name for pb in o.pose.bones]
        doc["armatures"].append({"name": o.name, "bones": bones, **array(f"arm_{i:03}.f32", (len(bones), 16))})

    keys, seen = [], set()
    for o in objects:
        key = getattr(o.data, "shape_keys", None) if o.data is not None else None
        if key is not None and key.name not in seen:
            seen.add(key.name)
            keys.append(key)
    doc["shape_keys"] = []
    for i, key in enumerate(keys):
        blocks = [kb.name for kb in key.key_blocks]
        doc["shape_keys"].append(
            {"name": key.name, "user": key.user.name, "blocks": blocks, **array(f"key_{i:03}.f32", (len(blocks),))}
        )

    cameras = [o for o in objects if o.type == "CAMERA"]
    doc["cameras"] = []
    doc["camera_fields"] = CAMERA_FIELDS
    for i, o in enumerate(cameras):
        doc["cameras"].append({"name": o.name, "data": o.data.name, **array(f"cam_{i:03}.f32", (6,))})

    curves = [o for o in objects if o.type == "CURVE"]
    doc["curves"] = []
    for i, o in enumerate(curves):
        oe = o.evaluated_get(dg)
        P = len(curve_points(oe.to_curve(dg, apply_modifiers=True)))
        oe.to_curve_clear()
        kinds = [s.type for s in o.data.splines]
        doc["curves"].append({"name": o.name, "splines": kinds, **array(f"curve_{i:03}.f32", (P, 4))})

    influences = []
    for o in objects:
        for bone, con, path in animated_influences(o):
            influences.append((o, bone, con, path))
    doc["influences"] = {
        "entries": [{"owner": o.name, "bone": b, "constraint": c} for o, b, c, _ in influences],
        **array("influences.f32", (len(influences),)),
    }

    # Buffers reused every frame.
    obj_buf = np.empty(N * 16, dtype=np.float32)
    hide_buf = np.empty(N, dtype=bool)
    arm_bufs = [np.empty(len(o.pose.bones) * 16, dtype=np.float32) for o in armatures]
    key_bufs = [np.empty(len(k.key_blocks), dtype=np.float32) for k in keys]
    arm_mm = [files[f"arm_{i:03}.f32"] for i in range(len(armatures))]
    key_mm = [files[f"key_{i:03}.f32"] for i in range(len(keys))]
    cam_mm = [files[f"cam_{i:03}.f32"] for i in range(len(cameras))]
    curve_mm = [files[f"curve_{i:03}.f32"] for i in range(len(curves))]
    mw, hr, inf = files["objects_matrix_world.f32"], files["objects_hide_render.f32"], files["influences.f32"]

    t_set = t_read = 0.0
    t0 = time.perf_counter()
    for fi, frame in enumerate(frames):
        a = time.perf_counter()
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        b = time.perf_counter()
        scene.objects.foreach_get("matrix_world", obj_buf)
        mw[fi] = obj_buf.reshape(N, 4, 4).transpose(0, 2, 1).reshape(N, 16)
        scene.objects.foreach_get("hide_render", hide_buf)
        hr[fi] = hide_buf
        for buf, o, mm in zip(arm_bufs, armatures, arm_mm):
            o.pose.bones.foreach_get("matrix", buf)
            mm[fi] = buf.reshape(-1, 4, 4).transpose(0, 2, 1).reshape(-1, 16)
        for buf, key, mm in zip(key_bufs, keys, key_mm):
            key.key_blocks.foreach_get("value", buf)
            mm[fi] = buf
        for o, mm in zip(cameras, cam_mm):
            d = o.evaluated_get(dg).data
            mm[fi] = [getattr(d, f) for f in CAMERA_FIELDS]
        for o, mm in zip(curves, curve_mm):
            oe = o.evaluated_get(dg)
            pts = curve_points(oe.to_curve(dg, apply_modifiers=True))
            oe.to_curve_clear()
            if pts.shape != mm.shape[1:]:
                raise RuntimeError(f"curve {o.name!r} has {len(pts)} points on frame {frame}, {mm.shape[1]} on the first")
            mm[fi] = pts
        if influences:
            inf[fi] = [o.evaluated_get(dg).path_resolve(p) for o, _, _, p in influences]
        t_set += b - a
        t_read += time.perf_counter() - b
        if fi % 200 == 0:
            print(f"truth_dump: frame {frame} ({fi + 1}/{F}) {time.perf_counter() - t0:.1f} s", flush=True)

    for mm in files.values():
        if isinstance(mm, np.memmap):
            mm.flush()
    total = time.perf_counter() - t0
    doc["timing"] = {
        "seconds": total,
        "frame_set_ms": 1000 * t_set / F,
        "read_ms": 1000 * t_read / F,
    }
    with open(os.path.join(out, "truth.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(
        f"truth_dump: {F} frames in {total:.1f} s; a frame: frame_set {1000 * t_set / F:.2f} ms,"
        f" reading {1000 * t_read / F:.2f} ms",
        flush=True,
    )


main()
