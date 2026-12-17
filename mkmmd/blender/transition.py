"""Layers of the cut effects, rendered next to the cut's frames (docs/design.md: Shots: Transitions and inserts, Glitches).

    layers = Layers(scene, looks, aspect, frames_dir, demands)   # demands: mkmmd.core.transition.demands for this render
    for f in frames:
        scene.frame_set(f)
        layers.run(f)                       # writes what frame f's effects need and is not on disk yet

An item is one of the plan's demands: a `plate` (a shot seen through its own camera and look, as the cut would show it),
a `matte` (a silhouette shot's figure alone as coverage, and its frame without the figure), a `bare` frame (a glitch's shot
with the glitch's objects hidden: what is left when its figure has gone), a `figure` (a collage's objects alone as
coverage), a `point` (a world point, an expression of the `mk q` language, seen through a shot's camera: its place in the
frame, `p`, and `m`, how many frame heights a metre spans at its depth, which turns a size in metres into pixels; through a
fisheye, mkmmd.blender.fisheye: `depth` is then its distance and `m` the scale of a patch facing the camera). Each is
claimed with an empty file before it is drawn, so a stopped render resumes and several Blender processes share the frames;
the file that marks an item finished is written last. Cameras: the shot table's camera of the shot for the output aspect,
which `mk build` keyed over the frames the plan needs (`keyed` in the table). A plate seen through a fisheye is drawn by
Cycles (`mk render` has refused any other engine for it by then; `mk look` switches)."""
import contextlib
import json
import os

import bpy
import numpy as np
from mathutils import Vector

from ..core import shotstyle as SS
from ..core import transition as TR
from . import fisheye as FE
from . import looks_build as LB
from . import styles as ST
from .ops_core import _namespace


class Layers:
    def __init__(self, scene, looks, aspect, frames_dir, demands):
        self.sc, self.looks, self.aspect, self.dir = scene, looks, aspect, str(frames_dir)
        self.demands = {int(k): v for k, v in (demands or {}).items()}
        self.entries = {e["name"]: e for e in looks.table}
        self.frame = None
        self.done = 0

    def wants(self, frame):
        return int(frame) in self.demands

    def pending(self, frame):
        """Whether `frame` has an item that no process has claimed yet (nothing on disk for it)."""
        frame = int(frame)
        return any(not os.path.exists(os.path.join(self.dir, TR.rel_paths(item, frame)[-1]))
                   for item in self.demands.get(frame, []))

    # ---------------------------------------------------------------- cameras and files
    def _camera(self, shot, frame):
        entry = self.entries.get(shot)
        cam = (entry or {}).get("cameras", {}).get(self.aspect)
        if cam is None or cam not in bpy.data.objects:
            raise RuntimeError(f"shot {shot!r} has no camera for output {self.aspect!r} (run mk build)")
        keyed = entry.get("keyed")
        if keyed and not keyed[0] <= frame <= keyed[1]:
            raise RuntimeError(f"shot {shot!r}'s camera is keyed over frames {keyed[0]}..{keyed[1]}, not {frame}: a transition "
                               f"or insert in mk.toml needs it, run mk build again")
        return bpy.data.objects[cam]

    @contextlib.contextmanager
    def _through(self, shot, frame):
        """Look through `shot` at `frame`: the scene camera is that shot's (the markers that switch cameras on a frame change
        are set aside meanwhile) and the look is that shot's."""
        sc = self.sc
        cam = self._camera(shot, frame)
        markers = [(m.name, m.frame, m.camera) for m in sc.timeline_markers]
        old = sc.camera
        for m in list(sc.timeline_markers):
            sc.timeline_markers.remove(m)
        sc.camera = cam
        rs = ST.Restore()
        ims = sc.render.image_settings
        for k, v in (("file_format", "PNG"), ("color_mode", "RGB"), ("color_depth", "8"), ("compression", 15)):
            rs.attr(ims, k, v)
        try:
            self.looks.prepare(frame, self.aspect, shot=shot)
            yield
        finally:
            rs.run()
            for name, f, c in markers:
                sc.timeline_markers.new(name, frame=f).camera = c
            sc.camera = old

    def _claim(self, item, frame):
        """The item's absolute paths when this process may draw it, None when it is done or another process has it."""
        paths = [os.path.join(self.dir, p) for p in TR.rel_paths(item, frame)]
        for p in paths:
            os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            os.close(os.open(paths[-1], os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return None
        return paths

    # ---------------------------------------------------------------- items
    def run(self, frame):
        """Draw the missing items of `frame` (the scene is at that frame). Returns how many were drawn."""
        frame = int(frame)
        self.frame = frame
        todo = {}
        for item in self.demands.get(frame, []):
            paths = self._claim(item, frame)
            if paths:
                todo.setdefault(item["shot"], []).append((item, paths))
        n = 0
        for shot, items in todo.items():
            with self._through(shot, frame):
                for item, paths in items:
                    getattr(self, "_" + item["kind"])(item, paths)
                    n += 1
        self.done += n
        return n

    def _plate(self, item, paths):
        sc = self.sc
        if self.looks.kind:
            self.looks.render(paths[0])
        else:
            sc.render.filepath = paths[0]
            with FE.cycles(sc):
                bpy.ops.render.render(write_still=True)

    def _matte(self, item, paths):
        lk = self.looks
        if lk.kind not in ("silhouette", "vector"):
            raise RuntimeError(f"shot {item['shot']!r} has no flat look in output {self.aspect!r}: its figure cannot be a "
                               f"matte")
        p = lk.passes()
        ST._save(paths[0], lk.compose(p, subject=False))
        a = lk.matte()
        ST._save(paths[1], np.repeat(a[..., None], 3, axis=2))          # the coverage as grey: the CLI reads it back as such
        if float(a.max()) <= 0.0:
            print(f"WARNING shot {item['shot']!r} frame {self.frame}: no figure in the matte (is the subject out of frame, or "
                  f"hidden by `hide`?)", flush=True)

    def _bare(self, item, paths):
        if item.get("own"):
            raise RuntimeError(f"frame {self.frame}: a turn's other look (bare/{item['key']}/, the shot in its own look "
                               f"under a [[medium]] window) is drawn by mkr alone: mk render --engine mkr")
        rs = ST.Restore()
        try:
            names = SS.select(LB.object_records(self.sc), item["hide"])
            if not names:
                print(f"WARNING glitch {item['key']} frame {self.frame}: no object matches {item['hide']}", flush=True)
            for n in names:
                ST._hide(rs, bpy.data.objects[n])
            self._plate(item, paths)
        finally:
            rs.run()

    def _figure(self, item, paths):
        names = SS.select(LB.object_records(self.sc), item["objects"])
        a = self.looks.coverage(names)
        ST._save(paths[0], np.repeat(a[..., None], 3, axis=2))          # the coverage as grey, read back as such
        if not names or float(a.max()) <= 0.0:
            what = f"no object matches {item['objects']}" if not names else "the figure is not in the frame"
            print(f"WARNING figure {item['key']} frame {self.frame}: {what}", flush=True)

    def _point(self, item, paths):
        sc = self.sc
        ns = _namespace(None)
        ns["frame"] = self.frame
        try:
            co = Vector(eval(compile(item["expr"], "<mk transition>", "eval"), ns))     # noqa: S307 - the project's own expression
        except Exception as e:                                               # a bad expression is the project's to fix
            raise RuntimeError(f"point {item['key']}: {item['expr']!r} failed at frame {self.frame}: {e}") from None
        p = FE.view(sc, sc.camera, co)
        m = FE.scale(sc, sc.camera, co)
        with open(paths[0], "w", encoding="utf-8") as fh:
            json.dump({"p": [round(p.x, 6), round(1.0 - p.y, 6)], "depth": round(p.z, 4), "m": round(m, 6)}, fh)
