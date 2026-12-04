"""The part maker: the parts a native build lacks, made by ONE Blender process a build, started at the first miss.

    maker = partmaker.Maker(ctx)                  # starts nothing
    meta = maker.make(kind, name, build, args, kw, table=, files=, palette=, makers=, folder=, sc=)
    maker.close()                                 # ends the Blender, if one was started

`make` is what the native backend's `sc.part` does on a part that is missing or stale (`parts.fresh`): it sends the
request to a Blender started the way mk starts every Blender (mkmmd.bridge: `blender_command` on the bridge's empty
file, wrapped by `jobscope`, mkmmd.blender.runtime's `__serve__` loop on a Unix socket), which makes the part in a clean
file exactly as Blender's build makes it (mkmmd/blender/ops_parts.py: the empty file, the build's context, the scene
stage, the maker run through `part_dump.make`) and writes `folder` (default `parts.folder(ctx.cache)/<kind>_<name>`);
it answers part.json. The process stays for the build's next miss; `close` stops it. A maker that fails raises
`PartError` with the part's name and Blender's message; a Blender that dies or does not answer within `timeout`
(`$MK_PART_TIMEOUT`, default 1800 s) too, with its log's tail.

The arguments go over as JSON (`encode`): the scene `{"$sc": 1}`, the build's context `{"$ctx": 1}`, a datablock
`{"$id": [bpy.data collection, name]}` (one that came from a part: with `"$from": [kind, name]`, and that part's maker
runs first in the clean file: a motion is made on its model; the scene says where a datablock came from in
`sc.part_origin` {(collection, name): (kind, part name, its name in the part)}), a tuple, a plain object (`$obj`: its
class and the attributes that encode: a cast `Member`), numbers, strings, lists, dicts.

`stats`: Blender's start (seconds), the processes started (0 or 1), each part's seconds (Blender's clean file and the
make, the round trip, and `cpu`: the CPU seconds Blender spent on it).

The Blender dies with the process that started it (Linux: the parent-death signal, SIGKILL): a build that is killed
leaves no Blender waiting on its socket.
"""

import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid

import numpy as np

from . import parts as P


class PartError(RuntimeError):
    pass



def _die_with(parent):
    """A `preexec_fn`: the child is killed (SIGKILL) when the process `parent` ends (Linux's parent-death signal;
    nothing elsewhere). The signal follows the thread that started the child: a Maker is used from one thread."""
    def pre():
        try:
            libc = ctypes.CDLL(None, use_errno=True)
        except OSError:
            return
        prctl = getattr(libc, "prctl", None)
        if prctl is None:
            return
        prctl(1, signal.SIGKILL, 0, 0, 0)                 # PR_SET_PDEATHSIG
        if os.getppid() != parent:                         # the parent died before the signal was set
            os._exit(1)
    return pre

def encode(v, sc=None, ctx=None, origin=None, deps=None):
    """`v` as the request's JSON (module docstring); `deps` collects the parts a `$from` names."""
    if sc is not None and v is sc:
        return {"$sc": 1}
    if ctx is not None and v is ctx:
        return {"$ctx": 1}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, tuple):
        return {"$tuple": [encode(x, sc, ctx, origin, deps) for x in v]}
    if isinstance(v, list):
        return [encode(x, sc, ctx, origin, deps) for x in v]
    if isinstance(v, dict):
        return {str(k): encode(x, sc, ctx, origin, deps) for k, x in v.items()}
    id_type = getattr(type(v), "ID_TYPE", None)
    coll = P.ID_KINDS.get(id_type) if id_type else ("materials" if type(v).__name__ == "Material" else None)
    if coll is not None:
        o = (origin or {}).get((coll, v.name))
        if o is None:
            return {"$id": [coll, v.name]}
        kind, part, inner = o
        if deps is not None and (kind, part) not in deps:
            deps.append((kind, part))
        return {"$id": [coll, inner], "$from": [kind, part]}
    if hasattr(v, "__dict__") and not callable(v):
        attrs = {}
        for k, x in vars(v).items():
            try:
                attrs[k] = encode(x, sc, ctx, origin, deps)
            except PartError:
                continue                                  # an attribute Blender's maker cannot be given: left out
        return {"$obj": f"{type(v).__module__}:{type(v).__qualname__}", "attrs": attrs}
    raise PartError(f"cannot send a {type(v).__name__} to Blender's part maker")


def _plain(v):
    """A key's input (a table, a palette) as JSON as mkmmd.cache.key reads it (tuples as lists, numpy as numbers):
    Blender's side keys exactly what the native side's `parts.fresh` will."""
    return json.loads(json.dumps(v, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def _maker_name(m):
    """A maker or a builder as Blender's side names it: "package.module:function", "library:<builder>"."""
    if isinstance(m, str):
        return m
    return f"{m.__module__}:{m.__qualname__}"


class Maker:
    """The part maker of one build (module docstring)."""

    def __init__(self, ctx, timeout=None):
        self.ctx = ctx
        self.timeout = float(timeout or os.environ.get("MK_PART_TIMEOUT", 1800))
        self.proc = self.sock = self.log = self.jobdir = None
        self.stats = {"processes": 0, "start": None, "start_cpu": None, "parts": []}

    # ------------------------------------------------------------------------------------------------ the process
    def _job(self, op, args):
        from .. import config as CFG
        cfg = CFG.load()
        return {"op": op, "args": args, "project": self.ctx.project,
                "config": {"mmd_addon": cfg["mmd_addon"], "assets": cfg["assets"], "python": sys.executable,
                           "blender_memory": cfg["blender_memory"]}}

    def _start(self):
        from .. import bridge
        from .. import config as CFG
        from ..core import jobscope as JS
        t0 = time.perf_counter()
        cfg = CFG.load()
        if not os.path.exists(cfg["blender"]):
            raise PartError(f"Blender not found at {cfg['blender']} (set MK_BLENDER or ~/.config/mk/config.toml)")
        self.jobdir = CFG.cache_dir() / "jobs" / f"{time.strftime('%Y%m%d-%H%M%S')}-partmaker-{uuid.uuid4().hex[:6]}"
        self.jobdir.mkdir(parents=True)
        job_path, ready = self.jobdir / "job.json", self.jobdir / "ready.json"
        self.sock = str(self.jobdir / "s.sock")
        job_path.write_text(json.dumps(self._job("__serve__", {"socket": self.sock}), ensure_ascii=False),
                            encoding="utf-8")
        # Python's string hashes fixed (PYTHONHASHSEED=0: Blender reads it only with --python-use-system-env, and
        # then every PYTHON* variable, so the others are dropped): mmd_tools names its morph bindings
        # `mmd_bind<hash(name)>`, and a part made twice must be the same bytes.
        bl = bridge.blender_command(job_path, ready, None, cfg)
        bl = [bl[0], "--python-use-system-env", *bl[1:]]
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
        try:
            cmd = JS.wrap(bl, "Blender part maker", JS.share(cfg["blender_memory"]))
        except JS.JobScopeError as e:
            raise PartError(str(e)) from None
        self.log = self.jobdir / "blender.log"
        with open(self.log, "w", encoding="utf-8") as log:
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                         preexec_fn=_die_with(os.getpid()))
        self.stats["processes"] += 1
        while not ready.exists():
            if self.proc.poll() is not None:
                raise PartError(f"the part maker's Blender exited (code {self.proc.returncode}) before it was ready\n"
                                + self._tail())
            if time.perf_counter() - t0 > 300:
                self._kill()
                raise PartError("the part maker's Blender was not ready after 300 s\n" + self._tail())
            time.sleep(0.05)
        self.stats["start"] = round(time.perf_counter() - t0, 3)
        self.stats["start_cpu"] = round(self._cpu(), 3)

    def _tail(self, n=40):
        try:
            return "\n".join(open(self.log, encoding="utf-8", errors="replace").read().splitlines()[-n:])
        except (OSError, TypeError):
            return ""

    def _kill(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def _cpu(self):
        """The CPU seconds (user and system, every thread) Blender has spent so far; 0 when it is not running."""
        if self.proc is None:
            return 0.0
        try:
            with open(f"/proc/{self.proc.pid}/stat", encoding="ascii") as fh:
                f = fh.read().rsplit(")", 1)[1].split()
        except OSError:
            return 0.0
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")

    def _ask(self, job, what):
        """Send one job and wait for its answer, watching the process: (answer, seconds)."""
        t0 = time.perf_counter()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(self.sock)
            s.sendall(json.dumps(job, ensure_ascii=False).encode("utf-8") + b"\n")
            buf = b""
            while not buf.endswith(b"\n"):
                try:
                    chunk = s.recv(1 << 20)
                except socket.timeout:
                    if self.proc.poll() is not None:
                        code = self.proc.returncode
                        self.proc = None
                        raise PartError(f"{what}: Blender died (code {code})\n" + self._tail()) from None
                    if time.perf_counter() - t0 > self.timeout:
                        self._kill()
                        raise PartError(f"{what}: no answer from Blender after {self.timeout:.0f} s\n"
                                        + self._tail()) from None
                    continue
                if not chunk:
                    break
                buf += chunk
        if not buf:
            self._kill()
            raise PartError(f"{what}: Blender closed the connection\n" + self._tail())
        return json.loads(buf.decode("utf-8")), time.perf_counter() - t0

    # ------------------------------------------------------------------------------------------------ parts
    def request(self, kind, name, build, args=(), kw=None, table=None, files=(), palette=None, makers=(),
                folder=None, sc=None):
        """The request `make` sends (ops_parts' form)."""
        origin = getattr(sc, "part_origin", None) if sc is not None else None
        deps = []
        req = {"kind": kind, "name": name, "build": _maker_name(build),
               "args": [encode(a, sc, self.ctx, origin, deps) for a in args],
               "kw": {k: encode(x, sc, self.ctx, origin, deps) for k, x in (kw or {}).items()},
               "table": _plain(table), "files": [str(f) for f in files], "palette": _plain(palette),
               "makers": [_maker_name(m) for m in makers],
               "out": os.path.abspath(folder or os.path.join(P.folder(self.ctx.cache), f"{kind}_{name}")),
               "cache": self.ctx.cache, "deps": [], "frame": getattr(sc, "frame_current", None)}
        if getattr(self.ctx, "probe", None):           # the breathe probe: Blender's Ctx takes the other palette
            req["probe"] = True
        base = os.path.dirname(req["out"])
        for dkind, dname in deps:
            p = os.path.join(base, f"{dkind}_{dname}", "part.json")
            with open(p, encoding="utf-8") as fh:
                meta = json.load(fh)
            if not meta.get("request"):
                raise PartError(f"part {kind} {name!r}: made on the part {dkind} {dname!r}, which the part maker did "
                                f"not make (no request in {p}): make it again first")
            req["deps"].append({"kind": dkind, "name": dname, "key": meta["key"], **meta["request"]})
        return req

    def make(self, kind, name, build, args=(), kw=None, table=None, files=(), palette=None, makers=(), folder=None,
             sc=None):
        """Make the part `kind` `name` in Blender (module docstring) and answer its part.json."""
        what = f"part {kind} {name!r}"
        req = self.request(kind, name, build, args, kw, table, files, palette, makers, folder, sc)
        for attempt in (0, 1):
            if self.proc is None:
                self._start()
            cpu = self._cpu()
            res, took = self._ask(self._job("make_part", req), what)
            if not res.get("ok"):
                raise PartError(f"{what}: {res.get('error')}\n{res.get('trace') or ''}")
            if not res["data"].get("restart"):
                break
            self.close()                # mk's code changed under this Blender (ops_parts._moved): a new one
            self.stats["restarts"] = self.stats.get("restarts", 0) + 1
        else:
            raise PartError(f"{what}: mk's code keeps changing under the part maker: "
                            f"{', '.join(res['data']['restart'][:5])}")
        self.stats["parts"].append({"part": f"{kind}_{name}", "seconds": round(took, 3),
                                    "cpu": round(self._cpu() - cpu, 3), **res["data"]})
        with open(os.path.join(req["out"], "part.json"), encoding="utf-8") as fh:
            return json.load(fh)

    def close(self):
        """End the Blender process, if one was started."""
        if self.proc is None:
            return
        try:
            self._ask({"op": "__stop__"}, "stopping the part maker")
            self.proc.wait(timeout=60)
        except (PartError, OSError, subprocess.TimeoutExpired):
            self._kill()
        self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def origins(meta, names, kind, name):
    """{(collection, name in the scene): (kind, part name, name in the part)} of a merged part's datablocks (part.json
    `meta`, its `order` of every kind (else its objects), the merge's mapping `names`): what the native backend keeps
    as `sc.part_origin`, so a later request that hands one of them to Blender has its part made first (a motion on
    its model, a ribbon's node group on its material parts). Collections (made by name) and images are left out."""
    held = meta.get("order") or {"objects": meta.get("objects", [])}
    return {(coll, names.get(coll, {}).get(n, n)): (kind, name, n)
            for coll, ns in held.items() if coll not in ("collections", "images") for n in ns}
