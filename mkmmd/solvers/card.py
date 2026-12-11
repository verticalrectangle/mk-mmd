"""Card: what the solvers on the card share (mkmmd.solvers.strands_gpu, cable_gpu, strap_gpu): mkr-solve's executable,
its plan and result files, and the run of a batch of solves that falls back to the CPU (cable_gpu's and strap_gpu's).
It imports no solver module, so editing one solver keeps the others' cached results (the build's cache key hashes a
solver's module and the mkmmd modules it imports: mkmmd.blender.build.solver_code).

mkr-solve is $MK_MKR_SOLVE, else <repo>/mkr/target/release/mkr-solve; it takes the GPU lock (mkmmd.gpulock) unless its
caller holds it. Its plan and result files are bundles: b"MKSOLV01", the JSON header's length (u64 LE), the header
{"scalars", "arrays": {name: {dtype, shape, offset}}}, padding to 16 bytes, the arrays (mkr/mkr-solve/src/lib.rs:
Bundle)."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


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


def save(path, arrays):
    """np.savez to `path`, whole or not at all."""
    with open(path + ".part", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".part", path)


def setups(pool, Solve, pairs, word):
    """Solve(IN) of every pair of `pairs` on `pool`'s threads, in their order; None for an input Solve cannot read,
    which is named on stderr with why (the build blames the solves a run leaves without a result: every one of a batch
    that stops on its first bad input)."""
    def one(pair):
        try:
            return Solve(pair[0])
        except (KeyError, ValueError, OSError, json.JSONDecodeError) as e:
            print(f"{word}: {pair[0]}: bad input: {type(e).__name__}: {e}", file=sys.stderr)
            return None
    return list(pool.map(one, pairs))


# ---------------------------------------------------------------- a batch on the card, the CPU where it cannot
def run(pairs, Solve, cpu_main, word, log=None):
    """Solve [(IN.npz, OUT.npz)] in one run of mkr-solve; returns the exit code (the worst of the solves'). `Solve` is a
    solver module's: Solve(IN) reads and sets up a solve (its .path the IN), .refused() says why mkr-solve cannot take
    it (or None), .plan(PLAN) writes its plan, .finish(RESULT) gives OUT's arrays (FloatingPointError for a non-finite
    one); the setups and finishes run on threads. A solve Solve refuses, and every solve when the card fails (mkr-solve's
    exit 4), is solved on the CPU by `cpu_main` (the numpy module's main: [IN, OUT] -> its exit code). `word` names the
    solver in the messages. An input Solve cannot read is named and is that solve's exit 2; the others are solved. Each
    OUT is written whole, and only for a solve that succeeded."""
    say = log or (lambda m: None)
    jobs, cpu, codes = [], [], []

    def on_cpu(inp, outp):
        code = cpu_main([inp, outp + ".cpu.npz"])
        if code == 0:
            os.replace(outp + ".cpu.npz", outp)
        return code

    def done(job):
        s, outp = job
        try:
            save(outp, s.finish(outp + ".res"))
            return 0
        except FloatingPointError as e:
            print(f"{e} ({outp})", file=sys.stderr)
            return 3

    with ThreadPoolExecutor(max(1, min(len(pairs), os.cpu_count() or 1, 8))) as pool:
        for s, (inp, outp) in zip(setups(pool, Solve, pairs, word), pairs):
            if s is None:
                codes.append(2)
                continue
            why = s.refused()
            if why is None:
                jobs.append((s, str(outp)))
            else:
                say(f"{word}: {inp}: {why}: solved on the CPU")
                cpu.append((str(inp), str(outp)))
        try:
            if jobs:
                try:
                    exe = binary()
                except RuntimeError as e:
                    print(f"{word}: {e}", file=sys.stderr)
                    return 2
                list(pool.map(lambda j: j[0].plan(j[1] + ".plan"), jobs))
                args = [a for _, outp in jobs for a in (outp + ".plan", outp + ".res")]
                ran = subprocess.run([str(exe)] + args, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                     check=False)
                for line in ran.stderr.splitlines():
                    say(line)
                if ran.returncode in (0, 3):
                    codes += pool.map(done, jobs)
                elif ran.returncode == 4:
                    print(f"{word}: the GPU failed (mkr-solve's exit 4): {len(jobs)} solved on the CPU", file=sys.stderr)
                    cpu += [(s.path, outp) for s, outp in jobs]
                else:
                    if log is None:                     # (a log has had every line)
                        print(ran.stderr[-3000:], file=sys.stderr)
                    codes.append(2)
            codes += pool.map(lambda p: on_cpu(*p), cpu)
            return max(codes, default=0)
        finally:
            for _, outp in pairs:
                for ext in (".plan", ".res", ".part", ".cpu.npz"):
                    try:
                        os.unlink(str(outp) + ext)
                    except FileNotFoundError:
                        pass
