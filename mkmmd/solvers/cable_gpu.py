"""Cable on the GPU: the cord of mkmmd.solvers.cable stepped by mkr-solve (mkr/mkr-solve: wgpu compute, cable.wgsl, one
workgroup per cord, in 64-bit floats). The build's engine for the cords wherever mkr-solve is built (as the hair's
`engine = "auto"`: mkmmd.blender.build.sim.gpu_solver); without it cable's own numpy.

Everything but the stepping is cable's own: the particles from the hung shape (cable.start, cable.Rope), the plug's
path on every substep (cable.path), the bodies on every frame (cable.worlds), the model's constants; mkr-solve steps
Rope.step (the rounds, the floor's friction, the taut pass) in doubles as numpy does, so the two agree to rounding until
a threshold (the floor's grip, a segment pulled taut, a body's surface) takes one way for one and the other for the other
(docs/design.md: Playing a worn guitar). OUT and its report are cable's; the report's engine is "gpu".

Command line:  python -m mkmmd.solvers.cable_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]
  IN / OUT as mkmmd.solvers.cable (its docstring). Every cord is solved in one run of mkr-solve, side by side on the card
  (the build hands it every cord at once); a cord past LIMITS is solved by cable on the CPU beside the run, and so is
  every cord when the card fails (mkr-solve's exit 4: said on stderr; the reports' engine says which ran). mkr-solve is
  strands_gpu.binary(); it takes the GPU lock. Exit codes (the worst of the solves'): 0 ok, 2 bad input, 3 the cord went
  non-finite. Each OUT is written whole, and only for a solve that succeeded. Plans and results (OUT.plan, OUT.res,
  removed after) are strands_gpu's bundles; a cord's plan has the scalar solver = "cable" (mkr/mkr-solve/src/cable.rs)."""
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import cable as C
from . import geom
from .strands_gpu import binary, read_bundle, write_bundle

VERSION = 1                     # bump when mkr-solve's results change: the build's cache key hashes this file, not the kernel
LIMITS = {"points": 512, "held points": 8}     # mkr-solve's cable::MAXN, MAXPIN
SH = 16                         # floats a body a frame in the plan (cable.wgsl)
KIND = {"sphere": 0, "capsule": 1, "box": 2}  # the kinds of a rig's bodies (geom.Shapes.body), in geom.KINDS' order


def _bodies(P, Ws, F):
    """The plan's bodies: (shapes (F, K, 16): centre or a, rotation row-major or b (and a capsule's middle), sizes;
    kind (K,); reach (K,): no point further from the centre (a capsule's: its middle) than this and its radius touches
    the body)."""
    K = sum(P[k]["n"] for k in KIND)
    shapes, kind, reach = np.zeros((F, K, SH)), np.zeros(K, np.int32), np.zeros(K)
    at = 0
    for k in KIND:
        b, n = P[k], P[k]["n"]
        if not n:
            continue
        s = slice(at, at + n)
        kind[s] = KIND[k]
        W = Ws[k]
        shapes[:, s, :3] = W[0]
        if k == "sphere":
            shapes[:, s, 12] = b["R"]
            reach[s] = b["R"]
        elif k == "capsule":
            shapes[:, s, 3:6], shapes[:, s, 6:9] = W[1], 0.5 * (W[0] + W[1])
            shapes[:, s, 12], shapes[:, s, 13] = b["R"], 1.0 / np.maximum(((W[1] - W[0]) ** 2).sum(-1), 1e-12)
            reach[s] = b["R"] + 0.5 * np.linalg.norm(b["b"] - b["a"], axis=1)
        else:
            shapes[:, s, 3:12] = W[1].reshape(F, n, 9)
            shapes[:, s, 12:15], shapes[:, s, 15] = b["half"], b["rnd"]
            reach[s] = np.linalg.norm(np.maximum(b["half"] - b["rnd"][:, None], 1e-6), axis=1) + b["rnd"]
        at += n
    return shapes, kind, reach * 1.001 + 1e-4          # rotations a hair from orthonormal move a surface that little


class Solve:
    """A cord (cable.read of IN.npz and its Rope); `plan` writes mkr-solve's plan, `finish` OUT's arrays."""

    def __init__(self, path):
        self.t0 = time.perf_counter()
        self.path = str(path)
        self.a = a = C.read(path)
        self.X0 = C.start(a["shape"], a["plug_pos"])
        self.rope = C.Rope(self.X0, a["radius"], a["floor_z"])

    def refused(self):
        """Why mkr-solve cannot take this cord (past one of LIMITS), or None."""
        for what, n in (("points", len(self.X0)), ("held points", len(self.rope.tail))):
            if n > LIMITS[what]:
                return f"{n} {what}: the GPU solver takes at most {LIMITS[what]}"
        return None

    def plan(self, path):
        a, rope = self.a, self.rope
        F, S = len(a["plug_pos"]), a["substeps"]
        dt = 1.0 / (a["fps"] * S)
        pos, dirs, settle = C.path(a["plug_pos"], a["plug_dir"], a["fps"], S, a["settle_s"])
        Ws = C.worlds(a["P"], a["src_R"], a["src_pos"])
        shapes, kind, reach = _bodies(a["P"], Ws, F) if Ws is not None else (np.zeros((F, 0, SH)), np.zeros(0, np.int32),
                                                                              np.zeros(0))
        r = float(rope.r[0])
        lim = C.MU * 9.81 * dt * dt
        scalars = {"solver": "cable", "n": len(self.X0), "pin": len(rope.tail), "nk": len(kind), "f": F,
                   "settle": settle, "substeps": S, "iters": C.ITERS, "every": C.COLLIDE_EVERY,
                   "L": rope.L, "r": r, "rm": float((rope.r - C.MARGIN)[0]), "decay": math.exp(-C.DRAG * dt),
                   "gdt2": float(C.GRAVITY[2] * dt * dt), "lim": lim, "slim": C.STICK * lim,
                   "hang": rope.L * (1.0 + C.TAUT), "drag": rope.L * (1.0 + C.DRAG_AT), "bend": C.BEND,
                   "free": C.ANCHOR_FREE}
        if rope.floor is not None:
            scalars.update(floor=rope.floor, lying=rope.floor + C.LYING, touch=float((rope.floor + rope.r + C.TOUCH)[0]))
        write_bundle(path, scalars, {"x0": self.X0, "plug": np.concatenate([pos, dirs], 1), "shapes": shapes,
                                     "kind": kind, "reach": reach})

    def finish(self, result):
        """OUT's arrays (x, report) from mkr-solve's result; raises FloatingPointError for a non-finite cord."""
        sc, arr = read_bundle(result)
        rec = arr["rec"]
        if not np.isfinite(rec).all():
            f = int(np.argmax(~np.isfinite(rec).all(axis=(1, 2))))
            raise FloatingPointError(f"cable: non-finite cord on frame {f}")
        x, rope = rec[..., :3], self.rope
        ln = np.linalg.norm(np.diff(x, axis=1), axis=2)
        stretch = float(max(np.max(ln - rope.L), 0.0) / rope.L)     # Rope.measure, over every frame at once
        floor = 0.0 if rope.floor is None else float(np.max(rope.floor + rope.r - C.MARGIN - x[..., 2]))
        rep = C.report(self.X0, rope.L, [stretch, float(max(rec[..., 3].max(), 0.0)), max(floor, 0.0)],
                       time.perf_counter() - self.t0, "gpu")
        rep["mkr_solve"] = {"adapter": sc.get("adapter"), "seconds": sc.get("seconds")}
        return {"x": x.astype(np.float32), "report": np.array(json.dumps(rep))}


def _save(path, arrays):
    """np.savez to `path`, whole or not at all."""
    with open(path + ".part", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".part", path)


def _on_cpu(inp, outp):
    """cable's own solve of IN to OUT; cable.main's exit code."""
    code = C.main([inp, outp + ".cpu.npz"])
    if code == 0:
        os.replace(outp + ".cpu.npz", outp)
    return code


def solve(pairs, log=None):
    """Solve the cords [(IN.npz, OUT.npz)] in one run of mkr-solve (their setups and finishes on threads); returns the
    exit code (the worst of the solves'). A cord past LIMITS, and every cord when the card fails, is solved by cable on
    the CPU. Each OUT is written whole, and only for a solve that succeeded."""
    say = log or (lambda m: None)
    jobs, cpu, codes = [], [], []
    with ThreadPoolExecutor(max(1, min(len(pairs), os.cpu_count() or 1, 8))) as pool:
        try:
            solves = list(pool.map(Solve, [p[0] for p in pairs]))
        except (KeyError, ValueError, OSError, json.JSONDecodeError) as e:
            print(f"cable: bad input: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        for s, (inp, outp) in zip(solves, pairs):
            why = s.refused()
            if why is None:
                jobs.append((s, str(outp)))
            else:
                say(f"cable: {inp}: {why}: solved on the CPU")
                cpu.append((str(inp), str(outp)))
        try:
            if jobs:
                try:
                    exe = binary()
                except RuntimeError as e:
                    print(f"cable: {e}", file=sys.stderr)
                    return 2
                list(pool.map(lambda j: j[0].plan(j[1] + ".plan"), jobs))
                args = [a for _, outp in jobs for a in (outp + ".plan", outp + ".res")]
                run = subprocess.run([str(exe)] + args, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                     check=False)
                for line in run.stderr.splitlines():
                    say(line)

                def done(job):
                    s, outp = job
                    try:
                        _save(outp, s.finish(outp + ".res"))
                        return 0
                    except FloatingPointError as e:
                        print(f"{e} ({outp})", file=sys.stderr)
                        return 3

                if run.returncode in (0, 3):
                    codes += pool.map(done, jobs)
                elif run.returncode == 4:
                    print(f"cable: the GPU failed (mkr-solve's exit 4): {len(jobs)} cords solved on the CPU",
                          file=sys.stderr)
                    cpu += [(s.path, outp) for s, outp in jobs]
                else:
                    print(run.stderr[-3000:], file=sys.stderr)
                    codes.append(2)
            codes += pool.map(lambda p: _on_cpu(*p), cpu)
            return max(codes, default=0)
        finally:
            for _, outp in pairs:
                for ext in (".plan", ".res", ".part", ".cpu.npz"):
                    try:
                        os.unlink(str(outp) + ext)
                    except FileNotFoundError:
                        pass


def main(argv=None):
    """python -m mkmmd.solvers.cable_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]. Returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or len(argv) % 2:
        print("usage: python -m mkmmd.solvers.cable_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]", file=sys.stderr)
        return 2
    return solve(list(zip(argv[::2], argv[1::2])), log=lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    sys.exit(main())
