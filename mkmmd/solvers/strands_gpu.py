"""Strands on the GPU: the model of mkmmd.solvers.strands stepped by mkr-solve (mkr/mkr-solve: wgpu compute, 32-bit
floats, one workgroup per solve). The build's engine wherever mkr-solve is built (`[sim.<cast>] engine = "auto"`, the
default; `"gpu"` asks for it, an error without it); without it "auto" is strands' own (numba, else numpy).

The setup is strands' own (its _Model and the numba engine's packing: parameters, collision enables, ties and their
colour classes, the chain-major bone order, the first frame's state), and so are the results' keys and report
(local_quats, report, a loop's hand back): only the stepping differs, the numba engine's kernels in WGSL. The GPU works
in 32-bit floats (WGSL has no 64-bit exp, log, sin, cos, atan2), so the particles agree with numba's to rounding until a
contact amplifies the difference (docs/design.md: Sim, `engine`).

Command line:  python -m mkmmd.solvers.strands_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]
  IN / OUT as mkmmd.solvers.strands (its docstring); the report's engine is "gpu". Several pairs are solved by one run of
  mkr-solve, side by side on the card (the build hands it every solve of a level at once). A solve past the kernel's
  LIMITS is refused (exit 2) unless its spec's engine is "auto": strands then solves it on the CPU beside the run (the
  report's engine is strands'). mkr-solve is $MK_MKR_SOLVE, else <repo>/mkr/target/release/mkr-solve; it takes the GPU
  lock (mkmmd.gpulock) unless its caller holds it. Exit codes (the worst of the solves'): 0 ok, 2 bad input, 3 the
  simulation went non-finite, 4 a GPU error. Each OUT is written whole, and only for a solve that succeeded.
Plan and result files of mkr-solve (OUT.plan, OUT.res beside OUT, removed after) are bundles: b"MKSOLV01", the JSON
header's length (u64 LE), the header {"scalars", "arrays": {name: {dtype, shape, offset}}}, padding to 16 bytes, the
arrays (mkr/mkr-solve/src/lib.rs: Bundle, Plan)."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import geom
from . import strands as ST

VERSION = 1                     # bump when mkr-solve's results change: the build's cache key hashes this file, not the kernel
NO_SHAPE = -1e38                # mkr-solve's depth where no shape is near (the numba engine's -1e300)
LIMITS = {"bones": 256, "chains": 128, "lateral links": 256, "shapes": 512}   # mkr-solve's MAXB, MAXC, MAXL, MAXK


def binary():
    """The mkr-solve executable: $MK_MKR_SOLVE, else the release build in the repository's mkr/ workspace."""
    given = os.environ.get("MK_MKR_SOLVE")
    path = Path(given).expanduser() if given else \
        Path(__file__).resolve().parents[2] / "mkr" / "target" / "release" / "mkr-solve"
    if not path.is_file():
        raise RuntimeError(f"mkr-solve not found at {path}: build it (`cargo build --release -p mkr-solve` in mkr/) or "
                           f"set MK_MKR_SOLVE")
    return path


# ---------------------------------------------------------------- bundles (mkr-solve's plans and results)
def write_bundle(path, scalars, arrays):
    """arrays: {name: ndarray of float64 / float32 / int32 / uint32}."""
    names = sorted(arrays)
    heads, off, blobs = {}, 0, []
    for n in names:
        a = np.ascontiguousarray(arrays[n])
        dt = {np.dtype("f8"): "<f8", np.dtype("f4"): "<f4", np.dtype("i4"): "<i4", np.dtype("u4"): "<u4"}[a.dtype]
        heads[n] = {"dtype": dt, "shape": list(a.shape), "offset": off}
        b = a.astype(dt, copy=False).tobytes()
        blobs.append(b + b"\0" * (-len(b) % 16))
        off += len(blobs[-1])
    head = json.dumps({"scalars": scalars, "arrays": heads}).encode()
    with open(path, "wb") as fh:
        fh.write(b"MKSOLV01" + np.uint64(len(head)).tobytes() + head + b"\0" * (-(16 + len(head)) % 16))
        for b in blobs:
            fh.write(b)


def read_bundle(path):
    data = Path(path).read_bytes()
    if data[:8] != b"MKSOLV01":
        raise ValueError(f"{path}: not a mkr-solve bundle")
    hl = int(np.frombuffer(data[8:16], "<u8")[0])
    head = json.loads(data[16:16 + hl])
    start = -(-(16 + hl) // 16) * 16
    arrays = {}
    for n, a in head["arrays"].items():
        dt = np.dtype(a["dtype"])
        count = int(np.prod(a["shape"])) if a["shape"] else 1
        arrays[n] = np.frombuffer(data, dt, count, start + a["offset"]).reshape(a["shape"])
    return head["scalars"], arrays


# ---------------------------------------------------------------- one solve: strands' model, planned for mkr-solve
def _bits(E):
    """(n, K) bools -> (n, ceil(K / 32)) uint32 words, shape k at bit k % 32 of word k // 32."""
    n, K = E.shape
    words = max(1, -(-K // 32))
    pad = np.zeros((n, words * 32), bool)
    pad[:, :K] = E
    return (pad.reshape(n, words, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(2).astype(np.uint32)


class Solve:
    """The input of one solve (strands.main's reading of IN.npz) and its model; `plan` writes mkr-solve's plan,
    `finish` turns mkr-solve's result into OUT.npz's arrays."""

    def __init__(self, path):
        t0 = time.perf_counter()
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        spec = json.loads(str(a["spec"]))
        self.engine = spec.get("engine", "auto")
        rig = spec["rig"]
        fps = float(spec.get("fps", 30.0))
        chains = geom.Chains(rig, spec.get("families"))
        chains.head, chains.end = np.asarray(a["head"], float), np.asarray(a["end"], float)
        if chains.head.shape != (len(chains), 3) or chains.end.shape != (len(chains), 3):
            raise ValueError(f"head / end must be ({len(chains)}, 3) for the chains of families {spec.get('families')}")
        armature = spec.get("armature", "")
        shapes = geom.Shapes()
        for s in spec["sources"]:
            shapes.src(*s)
        n_src = len(shapes.sources)
        if spec.get("model_bodies", True):
            geom.model_shapes(shapes, rig, armature, skip_bones=chains.chain_bones)
        for it in spec.get("colliders", []):
            shapes.add_item(it)
        anchor_src = np.array([shapes.src("bone", armature, name) for name in chains.anchor])
        if len(shapes.sources) != n_src:
            raise ValueError(f"spec.sources lacks {shapes.sources[n_src:]}")
        wind = ST.Wind(spec.get("wind"), a.get("carrier_vel"), fps) \
            if spec.get("wind") is not None or "carrier_vel" in a else None
        frames = tuple(int(f) for f in spec["frames"])
        self.window = tuple(int(f) for f in spec.get("window", frames))
        self.bone_rest_R = np.asarray(a["bone_rest_R"], float)
        loop = None if spec.get("loop") is None else int(spec["loop"]) - frames[0]
        if loop is not None and not 0 <= loop < frames[1] - frames[0]:
            raise ValueError(f"strands: loop = {loop}: the frame before clip time 0, inside the frames and before the last")
        M = ST._Model(chains, shapes, a["src_pos"], a["src_quat"], a["rest_R"], a["rest_p"], anchor_src,
                      spec.get("params"), frames, rig, fps, int(spec.get("substeps", 10)),
                      wind, bool(spec.get("use_masks", False)),
                      float(spec.get("anchor_free", geom.ANCHOR_FREE)), a.get("gravity"))
        total = spec.get("shapes_total")
        M.kun = M.K if total is None else int(total)
        if M.kun < M.K:
            raise ValueError(f"strands: shapes_total = {total}, fewer than the {M.K} shapes given")
        self.chains, self.M, self.wind, self.loop = chains, M, wind, loop
        self.settle_steps = int(float(spec.get("settle_s", 1.5)) / M.dt)
        out = ST._Out()
        out.xs, out.Ds = np.zeros((M.F, M.N, 3)), np.zeros((M.F, M.N, 3, 3))
        out.dep, out.who = np.full((M.F, M.N), -np.inf), np.full((M.F, M.N), -1, np.int64)
        self.out = out
        self.eng = ST._NumbaEngine(M, out, 1)           # the numba engine's packing (one group: every chain, every tie)
        self.eng.xs = self.eng.Ds = self.eng.dep = self.eng.who = None    # its own records: mkr-solve's instead
        self.setup_s = time.perf_counter() - t0

    def refused(self):
        """Why mkr-solve cannot take this solve (past one of LIMITS: its plan would be refused), or None."""
        M = self.M
        for what, n in (("bones", M.N), ("chains", len(M.roots)), ("lateral links", M.nlinks), ("shapes", M.K)):
            if n > LIMITS[what]:
                return f"{n} {what}: the GPU solver takes at most {LIMITS[what]}"
        return None

    def plan(self, path):
        """Write mkr-solve's plan of this solve."""
        M, e, wind = self.M, self.eng, self.wind
        N, C, K, F, S = M.N, len(M.roots), M.K, M.F, M.S
        (_, la, lb, ld0, lk, lrr, len_, lmid, sa, sb, sd0, sk2, ha, hc, hd0, hk) = e.groups[0]
        pos = np.arange(N) - e.cptr[e.chain_of]
        bone_f = np.column_stack([e.d0, e.Lc, e.alpha, e.rr, e.wgain, e.stick, e.sdec, e.decay, e.heavy, e.bcos])
        a_root = M.a_root
        chain_f = np.column_stack([M.root_local, e.carry, M.rest_root_T.reshape(C, 9)])
        shape_f, shape_src = np.zeros((K, 18)), np.zeros(K, np.int64)
        at = 0
        for kind in geom.KINDS:
            d, n = M.P[kind], M.P[kind]["n"]
            if not n:
                continue
            s = slice(at, at + n)
            shape_src[s] = d["src"]
            if kind == "sphere":
                shape_f[s, 5], shape_f[s, 6:9] = d["R"], d["c"]
            elif kind == "capsule":
                shape_f[s, 5] = d["R"] + 0.5 * np.linalg.norm(d["b"] - d["a"], axis=1)
                shape_f[s, 6:9], shape_f[s, 9:12] = d["a"], d["b"]
            else:
                shape_f[s, 5] = np.linalg.norm(d["half"], axis=1) if kind == "box" else np.hypot(d["R"], d["hh"])
                shape_f[s, 6:9] = d["M"][:, :3, 3]
                for q in range(3):
                    shape_f[s, 9 + 3 * q:12 + 3 * q] = d["M"][:, :3, q]
            at += n
        shape_f[:, :5] = e.sk
        # the air and gravity on every substep (strands.simulate's blocks), the settle's row last
        ks = np.repeat(np.arange(F - 1), M.substeps)
        taus = np.tile(np.arange(1, M.substeps + 1) / M.substeps, F - 1)
        ts = (ks + taus) / M.fps
        g = np.append(np.interp(np.minimum(ks + taus, F - 1), np.arange(F), M.gscale),
                      np.interp(np.minimum(np.zeros(1), F - 1), np.arange(F), M.gscale))
        air = np.zeros((len(ts) + 1, 10))
        modes = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        v0 = np.zeros(3)
        if wind is not None:
            t0 = np.zeros(1)
            air[:-1] = np.column_stack([wind.mean_at(ts), wind.displacement_at(ts), ts, wind.carrier_at(ts)])
            air[-1] = np.concatenate([wind.mean_at(t0)[0] - wind.carrier_at(t0)[0], wind.displacement_at(t0)[0], [0.0],
                                      np.zeros(3)])
            modes = wind.modes
            v0 = wind.carrier_at(t0)[0]
        tpush = ST.SMOOTH * np.log(M.kun + 1.0) + 1e-6
        nl = len(la)
        scalars = {"nb": N, "nc": C, "nk": K, "nl": nl, "nsa": len(sa), "nha": len(ha), "f": F, "nsrc": S,
                   "nwords": max(1, -(-K // 32)), "nmodes": len(modes[2]), "substeps": M.substeps,
                   "settle": self.settle_steps, "osrc": int(a_root[0]), "wind": wind is not None,
                   "turb": bool(wind is not None and wind.turbulence), "carries": bool(M.carries),
                   "bends": bool(M.bends), "dt": M.dt, "ftl": float(M.ftl), "sweeps": int(M.sweeps),
                   "samples": [float(s) for s in M.samples], "tpush": tpush, "cut": tpush + ST.REACH,
                   "v0": [float(v) for v in v0]}
        if self.loop is not None:
            scalars["loop"] = int(self.loop)
        if M.floor_z is not None:
            scalars["floor"] = float(M.floor_z)

        def runs(r):
            return np.array(r, np.int32).reshape(-1, 2)

        def i32(v):
            return np.asarray(v, np.int32)

        arrays = {
            "bone_f": bone_f, "bone_i": i32(np.column_stack([e.chain_of, pos])), "en": _bits(e.enable),
            "chain_i": i32(np.column_stack([e.cptr[:-1], np.diff(e.cptr), a_root])), "chain_f": chain_f,
            "shape_i": i32(np.column_stack([e.skind, shape_src])), "shape_f": shape_f,
            "src_pos": M.src_pos, "src_quat": M.src_quat,
            "x0": e.x, "tgt0": e.tgt, "tgtp0": e.tgt_prev, "d0": e.Dst.reshape(N, 9),
            "h0p": e.H0p, "dap": e.Dap.reshape(C, 9),
            "air": air, "gz": ((-9.81 * M.dt) * M.dt) * g,
            "kv": np.asarray(modes[0], float).reshape(-1, 3), "ae": np.asarray(modes[1], float).reshape(-1, 3),
            "ph": np.asarray(modes[2], float), "om": np.asarray(modes[3], float),
            "link_i": i32(np.column_stack([la, lb]).reshape(-1, 2)),
            "link_f": np.column_stack([ld0, lk, lrr, lmid.astype(float)]).reshape(-1, 4),
            "link_en": _bits(len_) if nl else np.zeros((0, max(1, -(-K // 32))), np.uint32),
            "link_runs": runs(M.link_runs),
            "sa_i": i32(np.column_stack([sa, sb]).reshape(-1, 2)), "sa_f": np.column_stack([sd0, sk2]).reshape(-1, 2),
            "sa_runs": runs(M.shear_runs),
            "ha_i": i32(np.column_stack([ha, hc]).reshape(-1, 2)), "ha_f": np.column_stack([hd0, hk]).reshape(-1, 2),
            "ha_runs": runs(M.shear_hruns),
        }
        write_bundle(path, scalars, arrays)

    def _records(self, rec, who, org, slots):
        """World particles, bone frames, depths and shapes of the result's records `slots` (chain-major bones)."""
        M = self.M
        o = M.src_pos[org[slots], M.a_root[0]]
        xs = rec[slots, :, :3].astype(float) + o[:, None, :]
        q = rec[slots, :, 4:8].astype(float)
        Ds = geom.quat_to_mat(q.reshape(-1, 4)).reshape(xs.shape[:2] + (3, 3))
        dep = rec[slots, :, 3].astype(float)
        dep[dep <= NO_SHAPE] = -1e300
        return xs, Ds, dep, who[slots].astype(np.int64)

    def finish(self, result, gpu_s, t_start):
        """OUT.npz's arrays (quats, x, pen, report) from mkr-solve's result file (gpu_s: its run's seconds, t_start:
        when the whole solve started); raises FloatingPointError for a non-finite state (strands' exit code 3)."""
        t0 = time.perf_counter()
        M, e, out, chains = self.M, self.eng, self.out, self.chains
        sc, arr = read_bundle(result)
        rec, who, org = arr["rec"], arr["who"], arr["org"]
        F = M.F
        eng = SimpleNamespace(order=e.order)
        eng.xs, eng.Ds, eng.dep, eng.who = self._records(rec, who, org, np.arange(F))
        ST._nonfinite(M, eng, 0, F)
        res_loop = None
        if self.loop is not None:                       # the second run from the clip's end, handed back (strands)
            k = self.loop
            first = [eng.xs.copy(), eng.Ds.copy(), eng.dep.copy(), eng.who.copy()]
            xs2, Ds2, dep2, who2 = self._records(rec, who, org, np.arange(F + k, 2 * F))
            eng.xs[k:], eng.Ds[k:], eng.dep[k:], eng.who[k:] = xs2, Ds2, dep2, who2
            ST._nonfinite(M, eng, k, F)
            res_loop = {"frame": M.f0 + k,
                        "residual_mm": round(float(np.linalg.norm(xs2[-1] - first[0][-1], axis=1).max()) * 1000, 2)}
            res_loop.update(ST._hand_back(eng, first, k, M))
        o = e.order
        out.xs[:, o], out.Ds[:, o], out.dep[:, o], out.who[:, o] = eng.xs, eng.Ds, eng.dep, eng.who
        res = ST.Result()
        res.frames, res.x, res.D = (M.f0, M.f0 + F - 1), out.xs, out.Ds
        b = np.maximum(out.dep, 0.0)
        res.pen = np.stack([b.max(1), np.median(b, 1), (b > 0.002).sum(1)], 1).astype(float)
        jb = np.argmax(out.dep, axis=1)
        d = out.dep[np.arange(F), jb]
        res.worst = [(float(max(d[i], 0.0)), M.bones[jb[i]], M.labels[out.who[i, jb[i]]] if d[i] > 0 else "-")
                     for i in range(F)]
        res.labels = M.labels
        res.anchor_pos, res.anchor_rot, res.anchor_rest_rot = M.anchor_pos, M.anchor_rot, M.rest_R[M.a_src]
        res.links, res.link_rest = np.stack([M.link_a, M.link_b], 1), M.link_d0
        res.engine = "gpu"
        res.loop = res_loop
        quats = ST.local_quats(chains, res, self.bone_rest_R)
        rep = ST.report(chains, res, self.window)
        seconds = {"setup": round(self.setup_s, 3), "gpu": round(gpu_s, 3),
                   "finish": round(time.perf_counter() - t0, 3), "total": round(time.perf_counter() - t_start, 3),
                   "mkr_solve": sc.get("seconds")}
        info = {"bones": chains.bones, "frames": list(res.frames), "engine": "gpu", "report": rep, "seconds": seconds,
                "adapter": sc.get("adapter")}
        if res_loop is not None:
            info["loop"] = res_loop
        return {"quats": quats, "x": res.x, "pen": res.pen, "report": np.array(json.dumps(info, ensure_ascii=False))}


def _save(path, arrays):
    """np.savez to `path`, whole or not at all."""
    with open(path + ".part", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".part", path)


def _on_cpu(inp, outp):
    """strands' own solve of IN to OUT (its engine "auto": numba when installed); strands.main's exit code."""
    code = ST.main([inp, outp + ".cpu.npz"])
    if code == 0:
        os.replace(outp + ".cpu.npz", outp)
    return code


def solve(pairs, log=None):
    """Solve [(IN.npz, OUT.npz)] in one run of mkr-solve (their setups and finishes on threads); returns the exit code
    (strands.main's, the worst of the solves'). A solve past LIMITS is refused alone, or with the engine "auto" solved
    by strands on the CPU beside the run. Each OUT is written whole, and only for a solve that succeeded."""
    t0 = time.perf_counter()
    jobs, cpu, codes = [], [], []
    with ThreadPoolExecutor(max(1, min(len(pairs), os.cpu_count() or 1, 8))) as pool:
        try:
            solves = list(pool.map(Solve, [p[0] for p in pairs]))
        except (KeyError, ValueError, OSError, json.JSONDecodeError) as e:
            print(f"strands: bad input: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        for s, (inp, outp) in zip(solves, pairs):
            why = s.refused()
            if why is None:
                jobs.append((s, str(outp)))
            elif s.engine == "auto":
                if log:
                    log(f"strands: {inp}: {why}: solved on the CPU")
                cpu.append((str(inp), str(outp)))
            else:
                print(f"strands: {inp}: {why} (engine \"auto\" solves it on the CPU)", file=sys.stderr)
                codes.append(2)
        try:
            if jobs:
                try:
                    exe = binary()
                except RuntimeError as e:
                    print(f"strands: {e}", file=sys.stderr)
                    return 2
                list(pool.map(lambda j: j[0].plan(j[1] + ".plan"), jobs))
            cpu = [pool.submit(_on_cpu, inp, outp) for inp, outp in cpu]
            if jobs:
                args = [a for _, outp in jobs for a in (outp + ".plan", outp + ".res")]
                t1 = time.perf_counter()
                run = subprocess.run([str(exe)] + args, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                     check=False)
                if log:
                    for line in run.stderr.splitlines():
                        log(line)
                gpu_s = time.perf_counter() - t1

                def done(job):
                    s, outp = job
                    try:
                        _save(outp, s.finish(outp + ".res", gpu_s, t0))
                        return 0
                    except FloatingPointError as e:
                        print(f"{e} ({outp})", file=sys.stderr)
                        return 3

                if run.returncode in (0, 3):
                    codes += pool.map(done, jobs)
                else:
                    print(run.stderr[-3000:], file=sys.stderr)
                    if run.returncode == 4:
                        print("strands: the GPU failed (mkr-solve's exit 4); `engine = \"numba\"` in [sim.<cast>] "
                              "solves on the CPU", file=sys.stderr)
                    codes.append(4 if run.returncode == 4 else 2)
            return max(codes + [f.result() for f in cpu], default=0)
        finally:
            for _, outp in pairs:
                for ext in (".plan", ".res", ".part", ".cpu.npz"):
                    try:
                        os.unlink(str(outp) + ext)
                    except FileNotFoundError:
                        pass


def main(argv=None):
    """python -m mkmmd.solvers.strands_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]. Returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or len(argv) % 2:
        print("usage: python -m mkmmd.solvers.strands_gpu IN.npz OUT.npz [IN.npz OUT.npz ...]", file=sys.stderr)
        return 2
    return solve(list(zip(argv[::2], argv[1::2])), log=lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    sys.exit(main())
