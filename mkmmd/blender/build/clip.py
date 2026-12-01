"""clip: where each shot camera starts seeing (docs/design.md: Shots: Clip ranges). On every frame the shots stage keyed
a camera over, its clip_start is keyed (CONSTANT) to mkmmd.core.clip.near of the nearest geometry it sees on that frame,
so the depth a render keeps is fine enough to hide what MMD models hide a hair behind the skin (drawn expressions).
Runs after everything that moves geometry, on the world a render sees: a freeze's held frame with the camera on its own
(mkmmd.blender.freeze).

When the bake follows in the same build, the stage leaves its work to the bake's loop over the frames (`Clip`, made
here, is `ctx.clip`): the depth search rides the bake's frame changes instead of a pass of its own, on the same scene, and
the bake keys the cameras and saves the .blend again after its loop. A bake whose loop evaluates the scene otherwise (render
settings or screen type shown for the loop: mkmmd.blender.build.bake_lit.Lit.changes) runs the pass first, as the stage."""
import json
import time

import bpy
import numpy as np

from ...core import clip as CL
from .. import depth as DP
from .. import freeze as FRZ
from .. import keys as K


class Clip:
    """The stage's work: `frame(f)` on the scene's frame f (after freeze.frame_set) searches each camera live on it,
    `key()` keys them and answers the report; `report` is the stage's report, filled by `key`."""

    def __init__(self, ctx, sc):
        table = json.loads(sc.get("mk_shots", "[]"))
        sizes = {o["name"]: o["size"] for o in ctx.project.get("outputs") or []}
        self.live = {}                                       # frame -> [(camera, picture size)]
        for e in table:
            a, b = e["keyed"]
            for out, cam in e["cameras"].items():
                size = sizes.get(out) or [sc.render.resolution_x, sc.render.resolution_y]
                for f in range(int(a), int(b) + 1):
                    self.live.setdefault(f, []).append((cam, size))
        self.depth, self.got, self.seconds = DP.Depth(), {}, 0.0
        self.report = {}

    def frame(self, f):
        cams = self.live.get(f)
        if not cams:
            return
        t0 = time.perf_counter()
        self.depth.frame()
        for cam, size in cams:
            near = self.depth.near(bpy.data.objects[cam], size)
            if near is not None:
                self.got.setdefault(cam, []).append((f, near))
        self.seconds += time.perf_counter() - t0

    def run(self, sc, frames=None):
        """Its own pass over the live frames (`frames`: those of them only)."""
        wins = FRZ.windows(sc)
        try:
            for f in sorted(self.live if frames is None else frames):
                FRZ.frame_set(sc, f, wins)
                self.frame(f)
        finally:
            FRZ.release()

    def key(self):
        """Key each camera's clip_start on the frames searched; the stage's report."""
        for cam, rows in self.got.items():
            K.set_fcurve(bpy.data.objects[cam].data, "clip_start", 0, [f for f, _ in rows], [v for _, v in rows],
                         interp="CONSTANT")
        v = np.array([n for rows in self.got.values() for _, n in rows])
        if len(v):
            self.report.update({"cameras": len(self.got), "frames": int(len(v)),
                                "near_m": [round(float(v.min()), 4), round(float(np.median(v)), 3),
                                           round(float(v.max()), 2)],
                                "touching": int((v <= CL.NEAR_MIN).sum())})
        return self.report


def run(ctx):
    sc = bpy.context.scene
    clip = Clip(ctx, sc)
    if not clip.live:
        return {}
    if "bake" in ctx.stages:                                 # the bake's loop does it (module docstring)
        ctx.clip = clip
        clip.report["in"] = "bake"
        return clip.report
    clip.run(sc)
    return clip.key()
