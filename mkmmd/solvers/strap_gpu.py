"""Strap on the GPU: the band of mkmmd.solvers.strap stepped by mkr-solve (mkr/mkr-solve: wgpu compute, strap.wgsl, one
workgroup per strap, in 64-bit floats). The build's engine for the straps wherever mkr-solve is built (as the hair's
`engine = "auto"`: mkmmd.blender.build.sim.gpu_solver); without it strap's own numpy.

Everything but the stepping is strap's own: the band's lengths and runs (strap.Band), where the prop and her skin put
the points, her skin under them and the way out of her on every frame (strap.setup), the model's constants, and from the
solved line the facings and the report (Band.faces, strap.report, once over every frame); mkr-solve steps Band.step (the
prediction, the bend, the rounds) in doubles as numpy does, so the two agree to rounding.

Command line:  python -m mkmmd.solvers.strap_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]
  IN / OUT as mkmmd.solvers.strap (its docstring). Every strap is solved in one run of mkr-solve, side by side on the
  card (the build hands it every strap at once); a strap past LIMITS is solved by strap on the CPU beside the run, and so
  is every strap when the card fails (mkr-solve's exit 4: said on stderr; the reports' engine says which ran): card.run.
  mkr-solve is card.binary(); it takes the GPU lock. Exit codes (the worst of the solves'): 0 ok, 2 bad input, 3 the
  band went non-finite. Each OUT is written whole, and only for a solve that succeeded. Plans and results (OUT.plan,
  OUT.res, removed after) are card's bundles; a strap's plan has the scalar solver = "strap"
  (mkr/mkr-solve/src/strap.rs)."""
import json
import sys
import time

import numpy as np

from . import card
from . import strap as S
from .card import read_bundle, write_bundle

VERSION = 1                     # bump when mkr-solve's results change: the build's cache key hashes this file, not the kernel
LIMITS = {"points": 256}        # mkr-solve's strap::MAXN


class Solve:
    """A strap (strap.read of IN.npz and strap.setup of it); `plan` writes mkr-solve's plan, `finish` OUT's arrays."""

    def __init__(self, path):
        self.t0 = time.perf_counter()
        self.path = str(path)
        self.a = a = S.read(path)
        self.band, self.tgt, self.under, self.up, self.dt, self.settle = S.setup(
            a["rest"], a["kind"], a["held"], a["carried"], a["under"], a["fps"], a["substeps"], a["slack"], a["standoff"],
            a["settle_s"])

    def refused(self):
        """Why mkr-solve cannot take this strap (past LIMITS), or None."""
        if self.band.n > LIMITS["points"]:
            return f"{self.band.n} points: the GPU solver takes at most {LIMITS['points']}"
        return None

    def plan(self, path):
        band, sub, dt = self.band, self.a["substeps"], self.dt
        has = np.isfinite(self.under).all(2)[..., None]
        frames = np.concatenate([self.tgt, np.where(has, self.under, 0.0), np.where(has, self.up, 0.0), has], 2)
        scalars = {"solver": "strap", "n": band.n, "f": len(self.tgt), "settle": self.settle, "substeps": sub,
                   "iters": S.ITERS}
        write_bundle(path, scalars, {
            # the constants (strap.wgsl's C_*), the substeps' weights as strap.simulate takes them
            "c": np.array([max(0.0, 1.0 - S.DRAG * dt), S.GRAVITY[2] * dt * dt, S.BEND, band.standoff]),
            "w": np.array([(s + 1) / sub for s in range(sub)]),
            "L": band.L, "u": band.u, "sa": band.sa, "sb": band.sb, "a": band.a.astype(np.int32),
            "b": band.b.astype(np.int32), "free": band.free.astype(np.int32), "pairs0": band.pairs[0].astype(np.int32),
            "pairs1": band.pairs[1].astype(np.int32), "frames": frames})

    def finish(self, result):
        """OUT's arrays (x, n, report) from mkr-solve's result; raises FloatingPointError for a non-finite band."""
        sc, arr = read_bundle(result)
        x = arr["x"]
        if not np.isfinite(x).all():
            f = int(np.argmax(~np.isfinite(x).all(axis=(1, 2))))
            raise FloatingPointError(f"strap: non-finite band on frame {f}")
        a = self.a
        faces = self.band.faces(x, a["held_n"], a["carried_n"])
        rep = S.report(self.band, x, time.perf_counter() - self.t0, "gpu")
        rep["mkr_solve"] = {"adapter": sc.get("adapter"), "seconds": sc.get("seconds")}
        return {"x": x.astype(np.float32), "n": faces.astype(np.float32), "report": np.array(json.dumps(rep))}


def solve(pairs, log=None):
    """Solve the straps [(IN.npz, OUT.npz)] in one run of mkr-solve, strap on the CPU where it cannot (card.run);
    returns the exit code."""
    return card.run(pairs, Solve, S.main, "strap", log)


def main(argv=None):
    """python -m mkmmd.solvers.strap_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]. Returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or len(argv) % 2:
        print("usage: python -m mkmmd.solvers.strap_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]", file=sys.stderr)
        return 2
    return solve(list(zip(argv[::2], argv[1::2])), log=lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    sys.exit(main())
