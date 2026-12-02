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

BLOCK = 16                 # frames: the boxes the search saw kept as one box in the world per object over these (`Reach`)
GROW = 1e-6                # m: that box grown by this before it is tested against a camera's view in other arithmetic


class Clip:
    """The stage's work: `frame(f)` on the scene's frame f (after freeze.frame_set) searches each camera live on it,
    `key()` keys them and answers the report; `report` is the stage's report, filled by `key`. `cams`: those cameras
    only (a camera made again on the built scene: build.recamera). `reach`: where the objects were (`Reach`)."""

    def __init__(self, ctx, sc, cams=None):
        table = json.loads(sc.get("mk_shots", "[]"))
        sizes = {o["name"]: o["size"] for o in ctx.project.get("outputs") or []}
        self.live = {}                                       # frame -> [(camera, picture size)]
        for e in table:
            a, b = e["keyed"]
            for out, cam in e["cameras"].items():
                if cams is not None and cam not in cams:
                    continue
                size = sizes.get(out) or [sc.render.resolution_x, sc.render.resolution_y]
                for f in range(int(a), int(b) + 1):
                    self.live.setdefault(f, []).append((cam, size))
        self.depth, self.got, self.seconds = DP.Depth(), {}, 0.0
        self.seen = {}                                       # "frame,j" -> [least depth, the object it is of] (`frame`)
        self.redo = []                                       # frames a partial search leaves for the whole scene
        self.reach = Reach()
        self.report = {}

    def frame(self, f, kept=None, live=()):
        """Search the cameras live on frame f. `kept` (a bake of one cast member's change: build/partial.py): the last
        bake's searches (`seen`: the least depth on the whole scene and the object it is of), on a scene where only the
        objects `live` and what they hang on are evaluated, the others as they were. The least of a set of objects is
        the least of the least of its parts, and an object that is not live is where it was, so its least is never below
        the kept one: when the kept one is of an object that is not live, the camera's least is the least of the kept
        one and of what is evaluated; when it is of a live one, what is evaluated, if that is not beyond the kept one.
        A frame where neither holds for one camera (or a camera that is itself live, or one the last bake did not
        search on it) is left whole to `redo` (searched on the whole scene after)."""
        cams = self.live.get(f)
        if not cams:
            return
        t0 = time.perf_counter()
        old = [kept.get(f"{f},{j}") for j in range(len(cams))] if kept is not None else None
        if old is not None and any(o is None or cam in live for o, (cam, _) in zip(old, cams)):
            self.redo.append(f)
            self.seconds += time.perf_counter() - t0
            return
        self.depth.frame()
        self.reach.add(f, self.depth)
        rows = []
        for j, (cam, size) in enumerate(cams):
            ob = bpy.data.objects[cam]
            d = self.depth.least(ob, size)
            who = self.depth.who
            if old is not None and d is not None and old[j][0] is not None:
                d0, w0 = old[j]
                if w0 is None or w0 not in live:
                    if d0 <= d:
                        d, who = d0, w0
                elif d > d0:                              # the live object it was of moved away: others may be nearer
                    self.redo.append(f)
                    self.seconds += time.perf_counter() - t0
                    return
            rows.append((j, cam, ob, d, who))
        for j, cam, ob, d, who in rows:
            self.seen[f"{f},{j}"] = [d, who]
            near = DP.near_of(d, ob)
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
            rows.sort(key=lambda r: r[0])                    # a partial search's redone frames come last (`frame`)
            K.set_fcurve(bpy.data.objects[cam].data, "clip_start", 0, [f for f, _ in rows], [v for _, v in rows],
                         interp="CONSTANT")
        v = np.array([n for rows in self.got.values() for _, n in rows])
        if len(v):
            self.report.update({"cameras": len(self.got), "frames": int(len(v)),
                                "near_m": [round(float(v.min()), 4), round(float(np.median(v)), 3),
                                           round(float(v.max()), 2)],
                                "touching": int((v <= CL.NEAR_MIN).sum())})
        return self.report


class Reach:
    """Where each object the search saw was in the world: per block of BLOCK frames, the box round every box it had on
    them (`add` after each Depth.frame()), kept by the build (`save`). A camera made again on the built scene searches
    with only the objects whose box comes into its view on one of its frames evaluated (`inside`): one that never does
    is outside it on every frame, so it never counts, and a frame change of a few objects is a fraction of the scene's."""

    def __init__(self):
        self.index, self.parts, self.blocks, self.last = {}, [], {}, None

    @classmethod
    def kept(cls, path, drop):
        """The Reach saved at `path` without the objects `drop` (a partial search adds theirs again); None when there is
        none to read."""
        try:
            with np.load(path, allow_pickle=False) as z:
                names, blocks, start = json.loads(str(z["names"])), z["blocks"], z["start"]
                idx, lo, hi = z["idx"], z["lo"], z["hi"]
        except (OSError, ValueError, KeyError):
            return None
        r = cls()
        keep = np.array([n not in drop for n in names], bool)
        for i, b in enumerate(blocks):
            s, e = start[i], start[i + 1]
            m = keep[idx[s:e]]
            if m.any():
                u = np.array([r.index.setdefault(names[j], len(r.index)) for j in idx[s:e][m]], np.int64)
                r.blocks[int(b)] = (u, lo[s:e][m], hi[s:e][m])
        return r

    def add(self, f, depth):
        if not len(depth.lo):
            return
        b = int(f) // BLOCK
        if b != self.last:
            self._close()
            self.last = b
        C = depth.lo[:, None, :] + CL.CORNERS[None] * (depth.hi - depth.lo)[:, None, :]
        W = np.einsum("kij,kcj->kci", depth.M[:, :3, :3], C) + depth.M[:, None, :3, 3]
        idx = np.array([self.index.setdefault(n, len(self.index)) for n in depth.names], np.int64)
        self.parts.append((idx, W.min(1), W.max(1)))

    def _close(self):
        """The block being filled: each object's boxes made one (with what an earlier visit to the block held)."""
        if not self.parts:
            return
        parts = self.parts + ([self.blocks[self.last]] if self.last in self.blocks else [])
        u, inv = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
        L, H = np.full((len(u), 3), np.inf), np.full((len(u), 3), -np.inf)
        np.minimum.at(L, inv, np.concatenate([p[1] for p in parts]))
        np.maximum.at(H, inv, np.concatenate([p[2] for p in parts]))
        self.blocks[self.last], self.parts = (u, L, H), []

    def save(self, path):
        self._close()
        names = sorted(self.index, key=self.index.get)
        blocks = sorted(self.blocks)
        sizes = [len(self.blocks[b][0]) for b in blocks]
        np.savez(path, names=np.array(json.dumps(names)), blocks=np.array(blocks, np.int64),
                 start=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                 idx=np.concatenate([self.blocks[b][0] for b in blocks] or [np.zeros(0, np.int64)]),
                 lo=np.concatenate([self.blocks[b][1] for b in blocks] or [np.zeros((0, 3))]),
                 hi=np.concatenate([self.blocks[b][2] for b in blocks] or [np.zeros((0, 3))]))


def inside(path, sc, live):
    """The names of the objects a build's Reach (saved at `path`) puts inside the view of a camera on one of its live
    frames (`live`: {frame: [(camera object, picture size)]}, each camera read on the frame as the search reads it), or
    None when that cannot be told (no reach kept, a frame of a block it does not hold, a camera that is not a
    perspective one): then the whole scene is evaluated."""
    try:
        with np.load(path, allow_pickle=False) as z:
            names, blocks, start = json.loads(str(z["names"])), z["blocks"], z["start"]
            idx, lo, hi = z["idx"], z["lo"] - GROW, z["hi"] + GROW
    except (OSError, ValueError, KeyError):
        return None
    at = {int(b): i for i, b in enumerate(blocks)}
    keep, wins = set(), FRZ.windows(sc)
    try:
        for f in sorted(live):
            i = at.get(int(f) // BLOCK)
            if i is None:
                return None
            s, e = start[i], start[i + 1]
            FRZ.frame_set(sc, f, wins)
            for cam, size in live[f]:
                cd = cam.data
                if cd.type != "PERSP":
                    return None
                to_cam = np.linalg.inv(np.array(cam.matrix_world.normalized(), float))
                sensor = cd.sensor_height if cd.sensor_fit == "VERTICAL" else cd.sensor_width
                view = CL.View(cd.lens, sensor, size, (cd.shift_x, cd.shift_y), cd.sensor_fit)
                keep.update(idx[s:e][np.isfinite(CL.corner_bounds(lo[s:e], hi[s:e], to_cam, view))].tolist())
    finally:
        FRZ.release()
    return sorted(names[i] for i in keep)


def run(ctx):
    sc = bpy.context.scene
    clip = Clip(ctx, sc)
    if not clip.live:
        return {}
    ctx.clip_reach = clip.reach                              # kept beside the build's stamp (recamera.record)
    if "bake" in ctx.stages:                                 # the bake's loop does it (module docstring)
        ctx.clip = clip
        clip.report["in"] = "bake"
        return clip.report
    clip.run(sc)
    return clip.key()
