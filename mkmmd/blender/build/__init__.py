"""mk build: assemble a scene from the project's mk.toml in one Blender session (docs/design.md: Building).

Stages run in order; each reads its own section of mk.toml and records what later stages need on the context:
  scene    fps, frame range (pre-roll before frame0), render size, collections
  sets     library set builders (sky, roads, tunnels, skylines, rooms) with their paths, surfaces and lights
  props    library or imported props placed in the world; their use points and colliders
  vehicles props driving along a set's path: lane, speed, body roll / pitch, spinning wheels, steering
  cast     models imported (no Bullet), named, placed
  pose     sitting / standing base pose, feet and hands on targets (leg IK, arm IK), fingers
  motion   VMD motions on NLA strips, retimed to the song's beats
  flight   [[flight]] props hung on their targets, their moves keyed relative to them (a gaze in perform finds them)
  perform  gaze, blinks, breathing, sway, beat bob, startles, expressions, lip sync, twitches
  ribbons  [[ribbon]] 3D paint strokes in the scene (crayon, toothpaste, neon), drawn on, kept clear of the cast
  shots    the cut: baked cameras per shot and output aspect (mounts, aim, lag, shake, framing, focus), markers
  lights   [[light]] rigs in palette colours (mounted, aimed, keyed) and the [look] colour pipeline
  text     [[text]] kinetic type on set and prop surfaces: fitted, palette-coloured, typewriter and keyed numbers
  keys     [[key]] keys on set, prop and object properties (fog, flashes, steam, visibility)
  breathe  [look] breathe: every colour taken from the palette driven between it and another palette over clip time
  sim      secondary motion (hair, ears, tails, skirts) solved outside Blender, baked to keys
  folds    fold shapes a joint angle drives (rig.json folds), keyed from the final pose on every frame
  cloth    garments' cloth copies (rig.json cloth) simulated with Blender's cloth, their faces following it
  marionette  a marionette's threads from the cross's anchors to her bones on every frame (after stepped)
  wire     [[flight]] props baked where their targets ended up (lag, heading, bank, perches), their wires drawn
  save     the .blend
Solvers run as `python -m <module> IN.npz OUT.npz` on the CLI's Python, side by side (those on the card all in one run),
cached by a hash of their inputs and of their code."""
import ast
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ... import memory as MEM
from ... import scn
from ...core import tables as TB
from ..runtime import CTX, op

PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the mkmmd package's folder
SOLVE_BYTES = 384e6                         # what a solver process holds beyond a few copies of its input
BATCHED = {"mkmmd.solvers.strands_gpu",     # solvers given every solve of a call in one process: one run on the card
           "mkmmd.solvers.cable_gpu", "mkmmd.solvers.strap_gpu"}

TIMELINE = "audio/timeline.json"            # where a table's `timeline` defaults to (`mk timeline analyze` writes it)
STAGES = ["scene", "sets", "props", "vehicles", "cast", "pose", "motion", "flight", "perform", "ribbons", "shots", "lights",
          "text", "keys", "breathe", "sim", "folds", "cloth", "stepped", "marionette", "wire", "yarn", "clip", "save",
          "bake"]


class BuildError(RuntimeError):
    pass


class Member:
    def __init__(self, name, spec):
        self.name = name
        self.spec = spec
        self.root = self.arm = None
        self.meshes = []
        self.rig = None
        self.pmx = None             # the model file the cast stage imported
        self.base = {}              # world-axis base rotations (bone -> Quaternion) the pose stage keyed
        self.ik = {}                # side -> (target empty, pole empty)
        self.hands = {}             # side -> the arm rig the pose stage keyed (goal, pole, constraints, ride, hand table)
        self.moves = None           # what the pose stage compiled the [[move]] entries from (pose.free_hands again)
        self.seat = None            # world seat frame used by the pose stage
        self.necks = {}             # side -> a fretting hand's neck grip {prop, entry, states, press} (perform rings strings)
        self.twitched = set()       # the bones perform's `twitch` keyed (the sim keeps the flick on a chain bone)
        self.carried = {}           # bone -> how far the settled base pose moved its head from rest (world), measured by
        #                             the pose stage before any motion strip plays: the moves' places go with it (`carry`)


def _solve_key(module, code, arrays):
    """`Ctx.solve_all`'s cache key of one call: the solver's module and code, then each array by name (its name, dtype,
    shape and C-order bytes), sha256's first 24 hex digits."""
    h = hashlib.sha256()
    h.update(module.encode())
    h.update(code.encode())
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.reshape(-1).view(np.uint8))              # its C-order bytes (tobytes()'s) without a copy
    return h.hexdigest()[:24]


def _load_result(path):
    """A cached solve's arrays (`Ctx.solve_all`)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class Ctx:
    def __init__(self, job, scene=None):
        """`job`: {project, config, args} (mkmmd.blender.runtime's); `scene`: the scene the stages talk to (mkmmd.scn), by
        default Blender's backend on Blender's scene."""
        self.project = job["project"] or {}
        self.data = self.project.get("data", {})
        self.root = self.project.get("root") or os.getcwd()
        self.fps = float(self.project.get("fps", 30))
        self.frame0 = int(self.project.get("frame0", 1))
        self.duration = float(self.project.get("duration", 10.0))
        sc = self.data.get("scene", {})
        self.end = int(sc.get("end", self.frame0 + round(self.duration * self.fps) - 1))
        self.start = int(sc.get("start", max(1, self.frame0 - int(3 * self.fps))))
        self.settle = int(sc.get("settle_frames", 24))           # rest -> base pose over these pre-roll frames
        self.cache = job["args"].get("cache") or os.path.join(self.root, ".mk", "cache")
        self.out = job["args"].get("out")                         # where the save stage writes the .blend
        self.stages = list(job["args"].get("stages") or STAGES)   # what this build runs
        self.python = job["config"].get("python")
        self.assets = job["config"].get("assets")
        self.cast = {}
        self.props = {}
        self.sets = {}
        from ...core import palette as PAL
        look = self.data.get("look", {})
        self.palette = PAL.get(look.get("palette", "rose-pine-moon"), look.get("slots"))
        self.probe = job["args"].get("probe")   # a breathe probe (build/breathe.py): the other palette, saved there
        if self.probe:
            from ...core import breathe as BR
            self.palette = BR.palettes(look)[1]
        self.probe_ready = job["args"].get("probe_ready")   # a probe mk build ran first: {folder, blend, stages, seconds}
        self.clip = None                         # the clip stage's work when it is left to the bake's loop (clip.py)
        self.shot_samples = None                 # what the shots stage read of the scene (shots.Sampler)
        self.look_owned = None                   # the cast's materials as the shots stage found them (shots._owned)
        self.clip_reach = None                   # where the objects the clip search saw were (clip.Reach)
        self.member = job["args"].get("member")   # the cast member whose tables alone changed: its bake (partial.py)
        self.baker = job["args"].get("baker") or "blender"   # the bake stage's: "native" (bake_native.py) or Blender's walk
        self.camera_states = self.camera_facts = None   # for a camera made again on the built scene (recamera.py)
        self.log_lines = []
        self.before_save = []          # checks on the finished scene (a pattern that must match what later stages make)
        self.t0 = time.time()
        if scene is None:
            from ..scn_bpy import Scene
            scene = Scene(self)
        self.sc = scn.use(scene)            # the scene the stages talk to (mkmmd.scn)
        self.start_file = scene.filepath    # the file the job's Blender started from (a probe starts from it too)

    # time
    def frame(self, t):
        return self.frame0 + t * self.fps

    def time(self, f):
        return (f - self.frame0) / self.fps

    @property
    def frames(self):
        return np.arange(self.start, self.end + 1)

    def path(self, rel):
        rel = os.path.expanduser(str(rel))
        return rel if os.path.isabs(rel) else os.path.join(self.root, rel)

    def log(self, *a):
        line = f"[{time.time() - self.t0:6.1f}s] " + " ".join(str(x) for x in a)
        self.log_lines.append(line)
        print("BUILD", line, flush=True)

    def section(self, name, cast_name=None):
        s = self.data.get(name, {})
        return s.get(cast_name, {}) if cast_name is not None else s

    def files(self, table, *more):
        """The files a table names (its strings that are files from the project's folder; `pmx:PATH` too) and `more`,
        sorted: what a part made from the table depends on besides the table (sc.part's `files`)."""
        out = set(more)

        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, str) and len(x) < 400:
                p = self.path(x.split(":", 1)[1] if x.startswith("pmx:") else x)
                if os.path.isfile(p):
                    out.add(p)
        walk(table)
        return sorted(out)

    def check_tables(self, section):
        """Refuse the project's `[<section>.<name>]` tables that name no cast member (the project's [[cast]], so a build that
        leaves out the cast stage checks the same) or hold a key the stage does not read (mkmmd.core.tables)."""
        try:
            TB.check_section(section, self.data.get(section), [c["name"] for c in self.data.get("cast", [])])
        except TB.TableError as e:
            raise BuildError(str(e)) from None

    def timeline(self, table, where):
        """The timeline JSON a table names with `timeline = "path"` (project-relative); without the key the project's own
        `audio/timeline.json`, where `mk timeline analyze` writes it. `where` names the table in the error."""
        ref = table.get("timeline", TIMELINE)
        try:
            with open(self.path(ref), encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            hint = "" if "timeline" in table else " (no `timeline` key: the default; run `mk timeline analyze` or set `timeline = \"path\"`)"
            raise BuildError(f"{where}: no timeline file {ref!r}{hint}") from None
        except (OSError, ValueError) as e:
            raise BuildError(f"{where}: cannot read the timeline {ref!r}: {e}") from None

    def cut_plan(self):
        """The cut's plan (mkmmd.core.transition.plan; raises its TransitionError). The stamp keeps what the build takes
        from it (mkmmd.core.buildstamp.cut: the frames each shot lends, the points the layers ask for), not the tables
        it is made of: an `[[fx]]` number those do not follow builds nothing again."""
        from ...core import transition as TR
        from . import reads as RD
        with RD.derived("cut"):
            return TR.plan(self.data, self.fps, self.frame0, self.palette)

    # solvers
    def solve(self, module, arrays, spec, tag):
        """One solve (`solve_all`): (output arrays, report dict)."""
        return self.solve_all([(module, arrays, spec, tag)])[0]

    def solve_all(self, calls):
        """Run solvers [(module, arrays, spec, tag)] as `python -m module IN.npz OUT.npz` on the CLI's Python. IN holds
        `arrays` plus `spec` (JSON text); each is cached by a hash of all of it and of the solver's code (`solver_code`:
        editing a solver invalidates its results, and only its) in <cache>/<solver>/<tag>-<key>.npz. Those not cached
        run side by side (a BATCHED solver's all in one process), as many at once as the cores and the memory hold, the
        biggest first. Returns [(output arrays, report dict)] in the order of `calls`, report being the solver's
        `report` JSON text when it writes one, with `cache`: {key, hit} (hit: the result was in the cache, not solved
        by this call). The keys are hashed, and the results read, on threads (one a call)."""
        jobs, todo = [], {}
        arrays_of = [dict(arrays, spec=np.array(json.dumps(spec, sort_keys=True, default=str)))
                     for module, arrays, spec, tag in calls]
        codes = {m: solver_code(m, os.path.join(self.cache, "solver_code.json")) for m, *_ in calls}
        with ThreadPoolExecutor(min(len(calls), os.cpu_count() or 1) or 1) as pool:
            keys = list(pool.map(lambda c: _solve_key(c[0][0], codes[c[0][0]], c[1]), zip(calls, arrays_of)))
        for (module, _, spec, tag), arrays, key in zip(calls, arrays_of, keys):
            d = os.path.join(self.cache, module.rsplit(".", 1)[-1])
            os.makedirs(d, exist_ok=True)
            j = {"module": module, "arrays": arrays, "tag": tag, "key": key, "dir": d,
                 "out": os.path.join(d, f"{tag}-{key}.npz"), "bytes": sum(np.asarray(a).nbytes for a in arrays.values())}
            jobs.append(j)
            if os.path.exists(j["out"]):
                self.log(f"{module}: cached {os.path.basename(j['out'])}")
            elif _adopt(module, arrays, tag, d, j["out"]):
                self.log(f"{module}: cached {os.path.basename(j['out'])} (its result under the key before {LEGACY})")
            else:
                todo.setdefault(j["out"], j)
        if todo:
            self._run_solvers(list(todo.values()))
        out = []
        with ThreadPoolExecutor(min(len(jobs), os.cpu_count() or 1) or 1) as pool:
            results = list(pool.map(_load_result, [j["out"] for j in jobs]))
        for j, res in zip(jobs, results):
            report = json.loads(str(res.pop("report"))) if "report" in res else {}
            report["cache"] = {"key": j["key"], "hit": j["out"] not in todo}
            out.append((res, report))
        return out

    def _run_solvers(self, todo):
        """Run the solves `todo` (solve_all's jobs): a BATCHED solver's all in one process (`python -m module IN OUT IN
        OUT ...`, started first), the others a process each, the biggest first, another whenever `room_for` one. A
        failure stops the launching, lets the running ones finish (their results are cached) and raises, naming the
        solve; a batch's other solves keep theirs (it writes each OUT whole, and only for a solve that succeeded)."""
        if not self.python:
            raise BuildError("no solver Python configured (the CLI passes its own interpreter)")
        env = dict(os.environ)
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        todo = sorted(todo, key=lambda j: -j["bytes"])
        runs = [[j for j in todo if j["module"] == m] for m in dict.fromkeys(j["module"] for j in todo)
                if m in BATCHED] + [[j] for j in todo if j["module"] not in BATCHED]
        running, failed = [], []
        while running or (runs and not failed):
            while runs and not failed and room_for(sum(j["bytes"] for j in runs[0]), running):
                jobs, args = runs.pop(0), []
                for j in jobs:
                    mine = os.path.abspath(os.path.join(j["dir"], f"{j['tag']}-{j['key']}.{os.getpid()}"))   # this
                    j["inp"], j["part"] = mine + ".in.npz", mine + ".npz"          # process's own files: a breathe
                    np.savez(j["inp"], **j["arrays"])                             # probe may solve beside us
                    args += [j["inp"], j["part"]]
                r = {"jobs": jobs, "module": jobs[0]["module"], "bytes": sum(j["bytes"] for j in jobs),
                     "err": mine + ".err", "t0": time.time()}
                if len(jobs) > 1:
                    self.log(f"{r['module']}: {len(jobs)} solves in one run")
                with open(r["err"], "wb") as err:              # run from the mkmmd whose code the key hashed
                    r["proc"] = subprocess.Popen([self.python, "-m", r["module"]] + args, cwd=os.path.dirname(PKG),
                                                 stdin=subprocess.DEVNULL, stdout=err, stderr=err, env=env)
                running.append(r)
            done = [r for r in running if r["proc"].poll() is not None]
            if not done:
                time.sleep(0.05)
                continue
            running = [r for r in running if r["proc"].returncode is None]   # (jobs hold arrays: no == on them)
            for r in done:
                code, module = r["proc"].returncode, r["module"]
                with open(r["err"], encoding="utf-8", errors="replace") as fh:
                    tail = fh.read()[-3000:]
                os.unlink(r["err"])
                lost = [j["tag"] for j in r["jobs"]
                        if not os.path.exists(j["part"]) or (code != 0 and module not in BATCHED)]
                among = (f" in one run that left {len(lost)} solves without a result ({', '.join(lost)}: the solver's "
                         f"lines below say which stopped it, every input is kept beside this one)"
                         if len(lost) > 1 else "")
                for j in r["jobs"]:
                    if not os.path.exists(j["part"]) or (code != 0 and module not in BATCHED):   # the input stays
                        kept = os.path.join(j["dir"], f"{j['tag']}.failed.in.npz")               # for a rerun by hand
                        os.replace(j["inp"], kept)
                        failed.append(f"{module} {j['tag']} failed ({code}){among}; its input is kept: `"
                                      f"{os.path.basename(self.python)} -m {module} {kept} OUT.npz` reruns it:\n{tail}")
                        if running:
                            self.log(f"{module} {j['tag']} failed: {len(running)} running solves finish first")
                        continue
                    os.unlink(j["inp"])
                    os.replace(j["part"], j["out"])        # whole or not at all for a build that reads it meanwhile
                    self.log(f"{module}: solved in {time.time() - r['t0']:.1f}s ({j['tag']})")
        if failed:
            raise BuildError(failed[0])


def room_for(size, running):
    """Whether another solve may start beside the `running` ones (solve_all's jobs): one a core, and the memory
    available, less what the solves started in the last 10 s have yet to take, holds it (its input of `size` bytes a
    few times over and SOLVE_BYTES); the first always starts."""
    if not running:
        return True
    if len(running) >= (os.cpu_count() or 1):
        return False
    avail = MEM.available()
    young = sum(8 * j["bytes"] + SOLVE_BYTES for j in running if time.time() - j["t0"] < 10)
    return avail is None or avail - young >= 8 * size + SOLVE_BYTES


_FILES, _CODE = {}, {}           # solver module -> the files it runs; their stamps -> their hash


def _stamps(paths):
    """[(path, mtime ns, size)] of `paths` and of their folders (a module added to a package changes its folder)."""
    out = []
    for p in sorted(set(paths) | {os.path.dirname(p) for p in paths}):
        st = os.stat(p)
        out.append([p, st.st_mtime_ns, st.st_size])
    return out


def solver_code(module, memo=None):
    """A hash of the code a solver runs: its module's source and the sources of the mkmmd modules it imports (at any
    depth of the file, relative or absolute), followed through. Editing a solver, or what it imports, invalidates its
    results; editing another solver does not. `memo`: a JSON file keeping each module's files and hash by their
    (path, mtime, size) and their folders' (a build's cache): while none of them changed, nothing is parsed or read."""
    if module not in _FILES and memo:
        try:
            with open(memo, encoding="utf-8") as fh:
                kept = json.load(fh).get(module)
            if kept and _stamps(kept["files"]) == kept["stamps"]:
                return kept["hash"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if module not in _FILES:
        files, todo = set(), [_module_file(module)]
        while todo:
            path = todo.pop()
            if path is None or path in files:
                continue
            files.add(path)
            with open(path, "rb") as fh:
                tree = ast.parse(fh.read())
            here = os.path.relpath(os.path.dirname(path), os.path.dirname(PKG)).split(os.sep)   # the importing package
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    todo += [_module_file(a.name) for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = here[:len(here) - node.level + 1] if node.level else []
                    mod = ".".join(base + (node.module.split(".") if node.module else []))
                    todo.append(_module_file(mod))
                    todo += [_module_file(f"{mod}.{a.name}") for a in node.names]
        _FILES[module] = sorted(files)
    stamp = tuple((p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in _FILES[module])
    if stamp not in _CODE:
        h = hashlib.sha256()
        for p, _, _ in stamp:
            with open(p, "rb") as fh:
                h.update(os.path.relpath(p, PKG).encode() + fh.read())
        _CODE[stamp] = h.hexdigest()
        if memo:
            try:
                with open(memo, encoding="utf-8") as fh:
                    got = json.load(fh)
            except (OSError, ValueError):
                got = {}
            got[module] = {"files": _FILES[module], "stamps": _stamps(_FILES[module]), "hash": _CODE[stamp]}
            tmp = f"{memo}.{os.getpid()}"
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(got, fh)
                os.replace(tmp, memo)
            except OSError:                              # a cache that cannot be written: hashed again next time
                pass
    return _CODE[stamp]


def _module_file(name):
    """The source file of mkmmd module `name` (a package's __init__.py), or None for a name outside mkmmd or one that
    is no module (an imported function)."""
    parts = name.split(".")
    if parts[0] != os.path.basename(PKG):
        return None
    base = os.path.join(PKG, *parts[1:])
    for path in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(path):
            return path
    return None


LEGACY = "88c91e3"               # the last commit whose solver keys hashed every file of mkmmd/solvers, not `solver_code`
_LEGACY = {}                     # solver module -> [(file name, bytes)] of mkmmd/solvers at LEGACY, or None


def _adopt(module, arrays, tag, d, out):
    """Keep a result solved under LEGACY's key for the same inputs as `out`'s, when the code the solver runs is the
    same now as then (`_legacy_files`): linked to `out`'s name. The cache of every project made before solver_code then
    still counts; a solver whose code changed since solves again."""
    legacy = _legacy_files(module)
    if legacy is None:
        return False
    h = hashlib.sha256()
    h.update(module.encode())
    for name, data in legacy:
        h.update(name.encode() + data)
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    old = os.path.join(d, f"{tag}-{h.hexdigest()[:24]}.npz")
    if not os.path.exists(old):
        return False
    try:
        os.link(old, out)
    except FileExistsError:
        pass
    except OSError:
        import shutil
        shutil.copyfile(old, out)
    return True


def _legacy_files(module):
    """mkmmd/solvers' .py files as commit LEGACY had them, [(file name, bytes)] in name order (what its key hashed),
    when every file `module` runs (solver_code) has the bytes it had then; else None, and without git or the commit."""
    if module not in _LEGACY:
        _LEGACY[module] = None
        repo = os.path.dirname(PKG)
        try:
            listing = subprocess.run(["git", "-C", repo, "ls-tree", "-r", LEGACY, "--", "mkmmd"], capture_output=True,
                                     text=True, check=True).stdout
            blobs = {}
            for line in listing.splitlines():
                meta, path = line.split("\t", 1)
                blobs[path] = meta.split()[2]
            solver_code(module)
            for f in _FILES[module]:
                with open(f, "rb") as fh:
                    data = fh.read()
                rel = "mkmmd/" + os.path.relpath(f, PKG).replace(os.sep, "/")
                if blobs.get(rel) != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
                    return None
            names = sorted(p for p in blobs if p.startswith("mkmmd/solvers/") and p.count("/") == 2 and p.endswith(".py"))
            got = []
            for p in names:
                got.append((p.rsplit("/", 1)[1], subprocess.run(["git", "-C", repo, "cat-file", "blob", blobs[p]],
                                                                  capture_output=True, check=True).stdout))
            _LEGACY[module] = got
        except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
            return None
    return _LEGACY[module]


def collection(name):
    """The collection `name` (made under the scene's collection when there is none): `sc.make("collection", name)`."""
    return scn.current().make("collection", name)


def link(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


@op("build")
def build(args):
    import importlib
    from . import reads as RD
    from . import recamera as RC
    from . import targets
    RD.start(CTX["project"])                           # what the build reads: `mk build` keeps it (core.buildstamp)
    targets.CAMERA.clear()
    job = {"project": CTX["project"], "config": CTX["config"], "args": args}
    ctx = Ctx(job)
    stages = args.get("stages") or STAGES
    report = {}
    if "breathe" in stages and not ctx.probe:          # the other palette's build runs beside this one (breathe.py)
        importlib.import_module(f"{__name__}.breathe").start(ctx)
    for st in STAGES:
        if st not in stages:
            continue
        t0 = time.time()
        RD.stage(st)
        if st == "save":
            out = ctx.path(args["out"])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            for p in ctx.props.values():               # checks resolve {type = "prop", prop = name} and read use points from these
                p.root["mk_colliders"] = json.dumps(p.colliders)
                p.root["mk_use"] = json.dumps(p.card.get("use", {}))
            for check in ctx.before_save:
                check()
            RC.facts(ctx)
            ctx.sc.save(out, frame=ctx.frame0)
            report["save"] = {"out": out}
        else:
            report[st] = importlib.import_module(f"{__name__}.{st}").run(ctx) or {}
            if st == "shots":
                RC.watch(ctx)
        report[st]["seconds"] = round(time.time() - t0, 2)
        if os.environ.get("MK_STAGE_DUMPS"):           # the scene file after every stage (stagedump.py)
            importlib.import_module(f"{__name__}.stagedump").after(ctx, st, report[st])
        ctx.log(st, "done")
    memo = getattr(ctx, "walk_memo", None)        # the walks' readings kept (walkmemo.py)
    if memo is not None:
        if list(stages) == list(STAGES):
            memo.prune()
        report["walks"] = dict(memo.stats, key_seconds=round(memo.stats["key_seconds"], 1))
    if ctx.probe:                                      # a breathe probe: saved for the build that started it
        importlib.import_module(f"{__name__}.breathe").save_probe(ctx)
    reads = RD.collect(sorted({f for files in _FILES.values() for f in files}))
    reads["camera"] = RC.record(ctx, args.get("samples"))
    if ctx.look_owned is not None and "save" in stages:       # for a look made again on the saved scene (relook.py)
        reads["look"] = {"owned": ctx.look_owned}
    return {"stages": report, "log": ctx.log_lines, "frames": [ctx.start, ctx.end], "frame0": ctx.frame0,
            "reads": reads}


@op("build_camera")
def build_camera(args):
    """Some shots' cameras made again on the scene the last build saved (recamera.py)."""
    from . import recamera
    return recamera.run(args)


@op("build_look")
def build_look(args):
    """The looks made again on the scene the last build saved (relook.py)."""
    from . import relook
    return relook.run(args)
