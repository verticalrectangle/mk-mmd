"""breathe on the native backend (build/breathe.py's `Breath` on graph RECORDS; docs: notes/breathe_doc.md).

- The probe (`NativeProbe`): this build's stages before breathe that can change what breathe compares (`probe_stages`)
  built again with the other palette by the native driver in a process of its own (`python -m
  mkmmd.native.breathe_records JOB RESULT`: `mkmmd.native.build.build`, so the build's stamp keeps an unchanged probe),
  started before the first stage and joined at breathe. Its folder `<cache>/breathe/` is stable (the stamp's key holds
  the job's paths); its palette-coloured parts are the part cache's `<kind>_<name>~breathe` (scn_native.part).
  Its end (`save_probe`): the scene file `<cache>/breathe/probe.scene` and in it `probe.json`: each object's material
  slots, the world's name, every material's lit record (`mat.lit`, else its part's capture), the node groups' captures,
  the images those name (with their files) and each mesh's dump folder.
- The comparison (`RecordBreath`): `Breath`'s rules, read on lit records (bake_lit's graph: nodes in Blender's order,
  inputs with `linked` and `value`, `props`, `ramp`, `image`, links) instead of node handles. Drivers go through
  `sc.drive` on the material, its `node_tree` (an embedded owner of the native model) and lights; a crossfade adds
  node records to the material's lit record, replayed from the records Blender made for them
  (`breathe_nodes.json`, from bed_b's golden bake: Mix RGBA, Gamma 1/2.2 and 2.2, ValToRGB, TexImage, Attribute);
  the probe's image rides in the record (`lit["images"]`: {name: its record with `src`, the file}); an attribute
  `<name>~breathe` is `sc.attribute` (handed over). Refused (NotModelled, the build goes to Blender): a shader node
  group or world graph that differs, a crossfade of a non-colour output or of a vertex-colour read, a material with
  no record."""
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

from ..core import breathe as BR
from .model_rna import NotModelled

PROP = "mk_breathe"
SUFFIX = "~breathe"
VAR = "m"
PROBE_FILE = "probe.json"
FIXED_LOG = 12
READS = {"ATTRIBUTE": "attribute_name", "VERTEX_COLOR": "layer_name"}

# Stages before breathe the probe leaves out: they change nothing breathe compares (materials, node groups, world,
# lights, the attributes a material reads) in any project (they key transforms, bones and actions only), and what a
# later stage of the probe reads of them changes no compared record either. Proof (bed_b, 4 Dec): the probe without
# them saves the same records as the probe of every stage scene .. keys (notes/breathe_doc.md), in 4.5 CPU s
# against 29.7 (the ribbons' keep-clear push on a still cast). `pose` and `motion` stay when the project has a
# `[perform]` table: the guitar strings' ring material (perform, strings.py) is made from what pose's hands play.
PROBE_SKIP = ("vehicles", "flight")
PROBE_SKIP_STILL = ("pose", "motion")

_NODES = None


def _templates():
    global _NODES
    if _NODES is None:
        with open(os.path.join(os.path.dirname(__file__), "breathe_nodes.json"), encoding="utf-8") as fh:
            _NODES = json.load(fh)
    return _NODES


def probe_stages(ctx):
    from ..blender.build import STAGES
    skip = PROBE_SKIP + (() if "perform" in ctx.data else PROBE_SKIP_STILL)
    return [s for s in STAGES[:STAGES.index("breathe")] if s in ctx.stages and s not in skip]


def _scene_path(out):
    return os.path.splitext(out)[0] + ".scene"


# ----------------------------------------------------------------------------------------------------- the probe
class NativeProbe:
    """The probe build in a process of its own (module docstring), running beside this build until `wait`."""

    def __init__(self, ctx, sp):
        self.palette = sp["palette"]
        self.stages = probe_stages(ctx)
        self.folder = os.path.join(ctx.cache, "breathe")
        os.makedirs(self.folder, exist_ok=True)
        self.out = os.path.join(self.folder, "probe.blend")
        self.scene = _scene_path(self.out)
        job_path, self.result, self.log_path = (os.path.join(self.folder, n)
                                                for n in ("job.json", "result.json", "probe.log"))
        if os.path.exists(self.result):
            os.unlink(self.result)
        job = {"root": str(ctx.root), "args": {"stages": self.stages, "out": self.out, "cache": ctx.cache,
                                               "probe": self.out}}
        with open(job_path, "w", encoding="utf-8") as fh:
            json.dump(job, fh, ensure_ascii=False)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
        for k in ("MK_STAGE_DUMPS", "MK_STAGE_DUMPS_SCENES", "MK_STAGE_PROFILE"):   # the probe writes nothing but its
            env.pop(k, None)                                                           # result: no dumps of its own
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.t0 = time.time()
        self.seconds = self.cpu = None
        self.proc = subprocess.Popen([sys.executable, "-m", "mkmmd.native.breathe_records", job_path, self.result],
                                     stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=root)
        import atexit
        atexit.register(self.stop)
        ctx.log(f"breathe: the probe build with {self.palette} started natively ({' '.join(self.stages)})")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if not self.log.closed:
            self.log.close()

    def wait(self):
        """The probe's scene folder once it is done; its failure raised (a refusal as NotModelled: Blender's)."""
        from ..blender.build import BuildError
        rc = self.proc.wait()
        self.log.close()
        self.seconds = round(time.time() - self.t0, 1)
        if not os.path.exists(self.result):
            raise BuildError(f"breathe: the probe build exited ({rc}) without a result; its log: {self.log_path}")
        with open(self.result, encoding="utf-8") as fh:
            res = json.load(fh)
        self.cpu, self.unchanged = res.get("cpu_s"), res.get("unchanged")
        if not res.get("ok"):
            if res.get("refusal"):
                raise NotModelled("breathe probe", f"{res.get('error')} (its log: {self.log_path})")
            raise BuildError(f"breathe: the probe build with {self.palette} failed (its log: {self.log_path}): "
                             f"{res.get('error')}")
        if not os.path.exists(os.path.join(self.scene, PROBE_FILE)):
            raise BuildError(f"breathe: the probe build saved nothing at {self.scene}")
        return self.scene


def main(argv=None):
    """The probe process: JOB {root, args} built by the native driver (stamped), RESULT {ok, error, refusal, cpu_s,
    seconds, unchanged} written whole."""
    job_path, result_path = argv if argv is not None else sys.argv[1:]
    t0, c0 = time.time(), time.process_time()
    from . import build as NB
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    try:
        from ..project import Project
        proj = Project.load(job["root"])
        res = NB.build({"project": proj.to_job(), "config": NB.config(), "args": job["args"]}, project=proj)
        failed = res.get("failed")
        out = {"ok": failed is None, "error": failed and failed["error"],
               "refusal": bool(failed and failed.get("refusal")), "stages_cpu": res.get("cpu"),
               "unchanged": bool(res.get("unchanged") or (res.get("stamps") or {}).get("unchanged"))}
    except Exception as e:  # noqa: BLE001  (the probe's failure, reported to the build that waits for it)
        out = {"ok": False, "error": f"{type(e).__name__}: {e}", "refusal": NB.is_refusal(e),
               "trace": traceback.format_exc()}
        print(out["trace"], file=sys.stderr)
    ch = os.times()
    out["cpu_s"] = round(time.process_time() - c0 + ch.children_user + ch.children_system, 2)
    out["seconds"] = round(time.time() - t0, 2)
    tmp = result_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(tmp, result_path)


# ------------------------------------------------------------------------------------------- captures and the save
def _lit_json(folder, memo):
    if folder not in memo:
        p = os.path.join(folder, "lit.json")
        doc = None
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
        memo[folder] = doc
    return memo[folder]


class Captures:
    """The parts' captures by this scene's names: materials, node groups, images ({name: record + `src`}), from the
    parts merged (their renames), then any part folder under the part cache (sorted: the shared folder before its
    `~breathe` one)."""

    KINDS = (("materials", "materials"), ("groups", "node_groups"), ("images", "images"))

    def __init__(self, sc, merged):
        self.sc, self.memo = sc, {}
        self.got = {k: {} for k, _ in self.KINDS}
        self.done = set()
        for folder, names in merged or ():
            self._take(folder, names or {})
        self.scanned = False

    def _take(self, folder, names):
        if folder in self.done:
            return
        self.done.add(folder)
        doc = _lit_json(folder, self.memo)
        if not doc:
            return
        for k, nk in self.KINDS:
            ren = names.get(nk) or {}
            for pn, rec in (doc.get(k) or {}).items():
                if k == "images":
                    rec = dict(rec, src=os.path.join(folder, rec["file"])) if rec.get("file") else dict(rec)
                self.got[k].setdefault(ren.get(pn, pn), rec)

    def get(self, kind, name):
        if name not in self.got[kind] and not self.scanned:
            self.scanned = True
            base = getattr(self.sc, "parts_dir", None)
            if base and os.path.isdir(base):
                for d in sorted(os.listdir(base)):
                    self._take(os.path.join(base, d), {})
        return self.got[kind].get(name)


def _merged(ctx):
    return getattr(ctx, "merged", None) or getattr(ctx.sc, "merged", None) or []


def _slots(sc):
    return {o.name: [s.material.name if s.material else None for s in o.material_slots]
            for o in sc.objects if len(o.material_slots)}


def save_probe(ctx):
    """The probe build's end (module docstring). As Blender's save of the probe's .blend, a material or node group no
    one uses is not in it (bed_b's `hwy_neon`: the set makes it, no slot holds it, so Blender's breathe never drives
    it): materials held by an object's slot or set by a geometry node graph (a part's evaluated mesh names it: bed_b's
    text `gantry_a_text`), node groups their graphs (or a group's) name."""
    sc = ctx.sc
    path = _scene_path(ctx.out)
    sc.goto(ctx.frame0)
    sc.save(path)
    caps = Captures(sc, _merged(ctx))
    used = {s.material.name for o in sc.objects for s in o.material_slots if s.material is not None}
    for folder, names in _merged(ctx):
        ev = os.path.join(folder, "meshes_eval")
        ren = (names or {}).get("materials") or {}
        for d in sorted(os.listdir(ev)) if os.path.isdir(ev) else ():
            with open(os.path.join(ev, d, "mesh.json"), encoding="utf-8") as fh:
                used.update(ren.get(n, n) for n in json.load(fh).get("materials") or () if n)
    mats = {}
    for m in sc.materials:
        rec = m.lit if m.lit is not None else caps.get("materials", m.name)
        if rec is not None and m.name in used:
            mats[m.name] = rec
    groups, todo = {}, list(mats.values())
    while todo:
        rec = todo.pop()
        for n in (rec.get("tree") or {}).get("nodes") or ():
            g = n.get("group")
            if g and g not in groups:
                grec = sc._group_caps.get(g) or caps.get("groups", g)
                if grec is not None:
                    groups[g] = grec
                    todo.append(grec)
    images = {}
    for rec in list(mats.values()) + list(groups.values()):
        for n in (rec.get("tree") or {}).get("nodes") or ():
            if n.get("image") and n["image"] not in images:
                im = caps.get("images", n["image"])
                if im is not None:
                    images[n["image"]] = im
    dirs = {}
    for o in sc.objects:
        if o.type == "MESH" and o.data is not None and o.name in sc.mesh_dirs:
            dirs.setdefault(o.data.name, os.path.abspath(str(sc.mesh_dirs[o.name])))
    w = sc.scene.world
    doc = {"palette": ctx.palette, "slots": _slots(sc), "world": w.name if w is not None else None,
           "materials": mats, "groups": groups, "images": images, "mesh_dirs": dirs}
    tmp = os.path.join(path, PROBE_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    os.replace(tmp, os.path.join(path, PROBE_FILE))


# ------------------------------------------------------------------------------------------------------- helpers
def _jcopy(x):
    """A copy of plain JSON data (records), several times faster than copy.deepcopy."""
    return json.loads(json.dumps(x))


def _vals(v):
    if isinstance(v, bool) or isinstance(v, str) or v is None:
        return None
    if isinstance(v, (int, float)):
        return (float(v),)
    try:
        return tuple(float(x) for x in v)
    except TypeError:
        return None


def _differ(a, b):
    return any(abs(x - y) > 1e-7 for x, y in zip(a, b))


def _ramp(r):
    return (r["interpolation"], r["color_mode"], r["hue_interpolation"],
            tuple((round(p, 7), tuple(round(c, 7) for c in col)) for p, col in r["stops"]))


def _links(tree):
    return {tuple(lk) for lk in tree["links"]}


def _node(tree, name):
    return next(n for n in tree["nodes"] if n["name"] == name)


def _sock(socks, ident):
    return next(s for s in socks if s["identifier"] == ident)


def _relink(tree):
    """Every socket's `linked` as bake_lit's graph sets it: an enabled link into or out of it."""
    into = {(lk[2], lk[3]) for lk in tree["links"]}
    out_of = {(lk[0], lk[1]) for lk in tree["links"]}
    for n in tree["nodes"]:
        for s in n["inputs"]:
            s["linked"] = (n["name"], s["identifier"]) in into
        for s in n["outputs"]:
            s["linked"] = (n["name"], s["identifier"]) in out_of


def _is_geometry(rec):
    return any(n["bl_idname"].startswith("GeometryNode") for n in (rec.get("tree") or {}).get("nodes") or ())


def _dump_attr(d, name):
    """(domain, data_type, values) of attribute `name` in the mesh dump folder `d`, or None."""
    from .scn_native import _geometry_from_dump
    with open(os.path.join(d, "mesh.json"), encoding="utf-8") as fh:
        meta = next((a for a in json.load(fh).get("attributes") or () if a["name"] == name), None)
    if meta is None:
        return None
    got = _geometry_from_dump(d).attributes.get(name)
    if got is None:
        return None
    return meta["domain"], meta["data_type"], np.asarray(got[1])


# -------------------------------------------------------------------------------------------------- the stage
def run(ctx, sp, probe):
    """build/breathe.py's `run` on the native backend: the mix keyed, the probe joined, the breath."""
    from ..blender import keys as K
    sc = ctx.sc.scene
    frames = [int(f) for f in ctx.frames]
    mixes = [BR.frame_mix(sp, ctx.fps, ctx.frame0, f) for f in frames]
    sc[PROP] = float(BR.frame_mix(sp, ctx.fps, ctx.frame0, ctx.frame0))
    K.set_fcurve(sc, f'["{PROP}"]', 0, frames, mixes, interp="LINEAR")
    t0 = time.time()
    try:
        folder = probe.wait()
        waited = round(time.time() - t0, 1)
        rep = RecordBreath(ctx, sp, frames, mixes).run(folder)
    finally:
        probe.stop()
    rep = {"breathes": True, "palette": sp["palette"], "keys": len(sp["keys"]),
           "probe": {"stages": probe.stages, "seconds": probe.seconds, "waited": waited, "cpu": probe.cpu,
                     "unchanged": probe.unchanged}, **rep}
    ctx.log(f"breathe: {rep['drivers']} drivers ({rep['sockets']} socket values, {rep['values']} RGB / Value nodes, "
            f"{rep['ramps']} ramps, {rep['images']} images, {rep['attributes']} attributes, {rep['lights']} lights); "
            f"the probe took {probe.seconds}s ({probe.cpu} CPU s), {waited}s of them waited for")
    if rep["fixed"]:
        ctx.log(f"WARNING breathe: {len(rep['fixed'])} values keep this build's colour: "
                + "; ".join(rep["fixed"][:FIXED_LOG]) + (" ..." if len(rep["fixed"]) > FIXED_LOG else ""))
    return rep


class RecordBreath:
    def __init__(self, ctx, sp, frames, mixes):
        self.ctx, self.sp, self.sc = ctx, sp, ctx.sc
        self.scene = ctx.sc.scene
        self.frames, self.mixes = frames, np.asarray(mixes, float)
        self.n = {"drivers": 0, "sockets": 0, "values": 0, "ramps": 0, "images": 0, "attributes": 0, "lights": 0,
                  "world": 0, "viewport": 0}
        self.fixed = []
        cast = set()
        for m in ctx.cast.values():
            if m.root is not None:
                cast.update(o.name for o in [m.root] + list(m.root.children_recursive))
        self.cast_objects = cast
        self.cast_mats = {s.material.name for o in self.sc.objects if o.name in cast for s in o.material_slots
                          if s.material is not None}
        self.caps = Captures(self.sc, _merged(ctx))
        self.done_trees = set()
        self.owned = set()

    def fix(self, where, why):
        self.fixed.append(f"{where}: {why}")

    def _esc(self, name):
        return self.sc.ext("g6").escape_identifier(self.sc, name)

    def _animated(self, owner, prefix=""):
        out = set()
        for p in self.sc.ext("g6").animated(self.sc, owner):
            out.add(p[len(prefix):] if prefix and p.startswith(prefix) else p)
        return out

    def lit(self, mat):
        """The material's lit record, set on it (its part's capture when the scene has none yet: the model's drivers
        on `diffuse_color` and `node_tree` resolve in it)."""
        if mat.lit is None:
            rec = self.caps.get("materials", mat.name)
            if rec is None:
                raise NotModelled(f"breathe: material {mat.name!r}", "no graph record (no lit record, no part)")
            mat.lit = rec
        return mat.lit

    def own(self, mat):
        """The material's lit record as this build's own copy, to edit (a crossfade's nodes)."""
        if mat.name not in self.owned:
            mat.lit = _jcopy(self.lit(mat))
            self.owned.add(mat.name)
        return mat.lit

    # ---------------------------------------------------------------------------------------------- drivers
    def drive(self, idb, path, index, expr):
        fc = self.sc.drive(idb, path, index, "SCRIPTED", expr, [(VAR, self.scene, f'["{PROP}"]')])
        self.n["drivers"] += 1
        return fc

    def drive_values(self, idb, path, colour, va, vb, scalar):
        for k, (a, b) in enumerate(zip(va, vb)):
            if abs(a - b) <= 1e-7:
                continue
            expr = BR.colour_expr(a, b, VAR) if colour and k < 3 else BR.number_expr(a, b, VAR)
            self.drive(idb, path, None if scalar else k, expr)

    # ---------------------------------------------------------------------------------------------- run
    def run(self, folder):
        from .scn_native import Scene
        with open(os.path.join(folder, PROBE_FILE), encoding="utf-8") as fh:
            probe = json.load(fh)
        self.probe = probe
        psc = Scene.read(folder)
        sc = self.sc
        mats = {m.name: m for m in sc.materials if m.library is None and m.name not in self.cast_mats}
        used = {s.material.name for o in sc.objects for s in o.material_slots if s.material is not None}
        pairs = {}
        for o in sc.objects:
            if o.name in self.cast_objects or o.name not in probe["slots"]:
                continue
            theirs = probe["slots"][o.name]
            for i, s in enumerate(o.material_slots):
                if s.material is None or s.material.name not in mats or i >= len(theirs) or theirs[i] is None:
                    continue
                prev = pairs.setdefault(s.material.name, theirs[i])
                if prev != theirs[i]:
                    self.fix(f"material {s.material.name}", f"the probe has {prev!r} and {theirs[i]!r} where it is")
        for name in mats:
            pairs.setdefault(name, name)
        meshes = self._attribute_meshes(mats)
        for name, m in mats.items():
            rb = probe["materials"].get(pairs[name])
            if rb is None:
                if name in used:
                    self.fix(f"material {name}", "the probe build has none like it")
                continue
            self.material(m, rb)
        for name, gb in probe["groups"].items():
            ga = sc._group_caps.get(name) or self.caps.get("groups", name)
            if ga is None or not self._tree_differs(ga.get("tree"), gb.get("tree")):
                continue
            if _is_geometry(ga):
                self.fix(f"node group {name}", "a geometry or other node group that differs does not breathe")
            else:
                raise NotModelled(f"breathe: shader node group {name!r}", "its graph differs between the palettes: "
                                  "a node group's drivers are not in the native model")
        world = self.scene.world
        if world is not None and probe.get("world") and probe["world"] in psc.worlds:
            self.world(world, psc.worlds[probe["world"]])
        lights = {}
        for la in sc.lights:
            if la.library is None and any(o.type == "LIGHT" and o.data is not None and o.data.name == la.name
                                          for o in sc.objects):
                lights[la.name] = la
        for name, la in lights.items():
            lb = psc.lights.get(name)
            if lb is not None:
                self.light(la, lb, psc)
        self.attributes(meshes, probe.get("mesh_dirs") or {})
        return {**self.n, "fixed": self.fixed}

    # ---------------------------------------------------------------------------------------------- materials
    def material(self, ma, rb):
        where = f"material {ma.name}"
        ra = self.lit(ma)
        va, vb = _vals(ra["settings"].get("diffuse_color")), _vals(rb["settings"].get("diffuse_color"))
        if va is not None and vb is not None and _differ(va, vb):
            if "diffuse_color" in self._animated(ma):
                self.fix(where, "its viewport colour is animated")
            else:
                self.drive_values(ma, "diffuse_color", True, va, vb, False)
                self.n["viewport"] += 1
        if ma.use_nodes and ra.get("tree") and rb.get("tree"):
            self.tree(ma, rb["tree"], where)

    def world(self, wa, wb):
        where = f"world {wa.name}"
        va, vb = _vals(wa.color), _vals(wb.color)
        if _differ(va, vb):
            if "color" in self._animated(wa):
                self.fix(where, "its colour is animated")
            else:
                self.drive_values(wa, "color", True, va, vb, False)
                self.n["world"] += 1
        ta, tb = wa._rec.get("tree"), wb._rec.get("tree")
        if wa.use_nodes and ta and tb and self._tree_differs(ta, tb):
            raise NotModelled(f"breathe: world {wa.name!r}", "its graph differs between the palettes: a world's "
                              "graph is not breathed natively yet")

    def _tree_differs(self, ta, tb):
        if not ta or not tb:
            return bool(ta) != bool(tb)
        if {n["name"] for n in ta["nodes"]} != {n["name"] for n in tb["nodes"]} or _links(ta) != _links(tb):
            return True
        bn = {n["name"]: n for n in tb["nodes"]}
        for a in ta["nodes"]:
            b = bn[a["name"]]
            for sa, sb in zip(a["inputs"], b["inputs"]):
                if sa["value"] is not None and not sa["linked"]:
                    x, y = _vals(sa["value"]), _vals(sb["value"])
                    if x is not None and y is not None and _differ(x, y):
                        return True
        return False

    def tree(self, ma, tb, where):
        """Breath.tree on the material `ma`'s record (its node tree an embedded owner: `ma.node_tree`)."""
        ta = ma.lit["tree"]
        if ma.name in self.done_trees:
            return
        self.done_trees.add(ma.name)
        names_a, names_b = {n["name"] for n in ta["nodes"]}, {n["name"] for n in tb["nodes"]}
        if names_a != names_b:
            self.fix(where, f"nodes only in one build ({', '.join(sorted(names_a ^ names_b)[:4])})")
            return
        if _links(ta) != _links(tb):
            self.fix(where, "its links differ between the builds")
            return
        nt = ma.node_tree
        anim = self._animated(nt) | self._animated(ma, prefix="node_tree.")
        bn = {n["name"]: n for n in tb["nodes"]}
        crossfades = []
        for a in list(ta["nodes"]):
            b = bn[a["name"]]
            nw = f"{where}: node {a['name']}"
            if a["bl_idname"] != b["bl_idname"]:
                self.fix(nw, f"{a['bl_idname']} here, {b['bl_idname']} in the probe")
                continue
            crossfades += self.node_props(a, b, nw, anim)
            for io in ("inputs", "outputs"):
                sa_all, sb_all = a[io], b[io]
                if len(sa_all) != len(sb_all):
                    self.fix(nw, f"its {io} differ")
                    continue
                if io == "outputs" and a["type"] not in ("RGB", "VALUE"):
                    continue
                for i, (sa, sb) in enumerate(zip(sa_all, sb_all)):
                    if sa["value"] is None or sa["identifier"] != sb["identifier"]:
                        continue
                    if io == "inputs" and sa["linked"]:
                        continue
                    va, vb = _vals(sa["value"]), _vals(sb["value"])
                    if va is None or vb is None:
                        if sa["value"] != sb["value"]:
                            self.fix(nw, f"{io} {sa['name']}: {sa['value']!r} / {sb['value']!r}")
                        continue
                    if len(va) != len(vb) or not _differ(va, vb):
                        continue
                    path = f'nodes["{self._esc(a["name"])}"].{io}[{i}].default_value'
                    if path in anim:
                        self.fix(nw, f"{io} {sa['name']} is animated")
                        continue
                    if sa["type"] in ("INT", "BOOLEAN"):
                        self.fix(nw, f"{io} {sa['name']}: whole numbers {va} / {vb}")
                        continue
                    self.drive_values(nt, path, sa["type"] == "RGBA", va, vb,
                                      len(va) == 1 and not isinstance(sa["value"], list))
                    self.n["values" if io == "outputs" else "sockets"] += 1
        for kind, a, b in crossfades:
            if kind == "ramp":
                self.ramp(ma, a, b)
            else:
                self.image(ma, a, b, where)

    def node_props(self, a, b, where, anim):
        out = []
        if a.get("ramp") is not None or b.get("ramp") is not None:
            if a.get("ramp") is None or b.get("ramp") is None or _ramp(a["ramp"]) != _ramp(b["ramp"]):
                if any(x.startswith(f'nodes["{self._esc(a["name"])}"].color_ramp') for x in anim):
                    self.fix(where, "its colour ramp is animated")
                else:
                    out.append(("ramp", a, b))
        if a["type"] in ("TEX_IMAGE", "TEX_ENVIRONMENT") and not self._same_image(a.get("image"), b.get("image")):
            out.append(("image", a, b))
        pa, pb = a.get("props") or {}, b.get("props") or {}
        for k in pa:
            if k == "image" or k not in pb:
                continue
            if pa[k] != pb[k]:
                self.fix(where, f"{k}: {pa[k]!r} / {pb[k]!r}")
        return out

    def _same_image(self, ia, ib):
        if ia is None or ib is None:
            return ia is None and ib is None
        ra, rb = self.caps.get("images", ia), self.probe["images"].get(ib)
        if ra is None or rb is None:
            return ra is None and rb is None and ia == ib
        if ra.get("src") and rb.get("src"):
            with open(ra["src"], "rb") as fa, open(rb["src"], "rb") as fb:
                return fa.read() == fb.read()
        return {k: v for k, v in ra.items() if k not in ("file", "src")} == \
            {k: v for k, v in rb.items() if k not in ("file", "src")}

    # ---------------------------------------------------------------------------------------------- crossfades
    def _new(self, tree, kind, name):
        n = _jcopy(_templates()[kind])
        n["name"] = n["label"] = name
        tree["nodes"].append(n)
        return n

    def _mix(self, ma, tree, a_name, sa, b_name, sb, tag, drives):
        """The (node, socket) that is a's `sa` at mix 0 and b's `sb` at mix 1 (Breath._mix), its factor's driver into
        `drives`."""
        if sa["type"] != "RGBA":
            raise NotModelled(f"breathe: material {ma.name!r} crossfade of {a_name!r}.{sa['identifier']}",
                              f"a {sa['type']} output (only colours' Mix / Gamma records are recorded)")
        mx = self._new(tree, "mix_RGBA", f"{tag}.mix")
        links = tree["links"]
        for j, (node, s, inp) in enumerate(((a_name, sa, "A_Color"), (b_name, sb, "B_Color"))):
            g = self._new(tree, "gamma_in", f"{tag}.in{j}")
            links.append([node, s["identifier"], g["name"], "Color"])
            links.append([g["name"], "Color", mx["name"], inp])
        fac = [s["identifier"] for s in mx["inputs"]].index("Factor_Float")
        drives.append(f'nodes["{self._esc(mx["name"])}"].inputs[{fac}].default_value')
        g = self._new(tree, "gamma_out", f"{tag}.out")
        links.append([mx["name"], "Result_Color", g["name"], "Color"])
        return g["name"], "Color"

    def crossfade(self, ma, tree, a, b_node, drives):
        for sa in a["outputs"]:
            outs = [lk for lk in tree["links"] if lk[0] == a["name"] and lk[1] == sa["identifier"]]
            if not outs:
                continue
            sb = _sock(b_node["outputs"], sa["identifier"])
            node, sock = self._mix(ma, tree, a["name"], sa, b_node["name"], sb, f"{a['name']}{SUFFIX}.{sa['identifier']}",
                                   drives)
            for lk in outs:
                tree["links"].remove(lk)
                tree["links"].append([node, sock, lk[2], lk[3]])

    def _same_inputs(self, tree, a, b_node):
        for sa in a["inputs"]:
            sb = _sock(b_node["inputs"], sa["identifier"])
            if sa["linked"]:
                lk = next(lk for lk in tree["links"] if lk[2] == a["name"] and lk[3] == sa["identifier"])
                tree["links"].append([lk[0], lk[1], b_node["name"], sb["identifier"]])
            elif sa["value"] is not None:
                sb["value"] = _jcopy(sa["value"])

    def _finish(self, ma, drives):
        _relink(ma.lit["tree"])
        for path in drives:
            self.drive(ma.node_tree, path, None, VAR)

    def ramp(self, ma, a, b):
        tree = self.own(ma)["tree"]
        a = _node(tree, a["name"])
        n = self._new(tree, "ShaderNodeValToRGB", f"{a['name']}{SUFFIX}")
        n["ramp"] = _jcopy(b["ramp"])
        self._same_inputs(tree, a, n)
        drives = []
        self.crossfade(ma, tree, a, n, drives)
        self._finish(ma, drives)
        self.n["ramps"] += 1

    def image(self, ma, a, b, where):
        ib = b.get("image")
        if ib is None or a.get("image") is None:
            self.fix(f"{where}: node {a['name']}", "an image in one build only")
            return
        rec = self.own(ma)
        tree = rec["tree"]
        a = _node(tree, a["name"])
        name = f"{a['image']}{SUFFIX}"
        img = self.probe["images"].get(ib)
        if img is None:
            raise NotModelled(f"breathe: image {ib!r} of the probe", "no capture of it")
        rec.setdefault("images", {})[name] = _jcopy(img)
        n = self._new(tree, "ShaderNodeTexImage", f"{a['name']}{SUFFIX}")
        for k in ("interpolation", "projection", "projection_blend", "extension"):
            n["props"][k] = a["props"][k]
        n["props"]["image"] = n["image"] = name
        self._same_inputs(tree, a, n)
        drives = []
        self.crossfade(ma, tree, a, n, drives)
        self._finish(ma, drives)
        self.n["images"] += 1

    # ---------------------------------------------------------------------------------------------- attributes
    def _reading(self, tree, where, seen):
        """{attribute: [(where, node name)]} of the nodes reading a mesh attribute in `tree` and its groups (`where`:
        the material's name, or None inside a group)."""
        out = {}
        for n in tree["nodes"]:
            p = n.get("props") or {}
            if n["type"] == "ATTRIBUTE" and p.get("attribute_type") == "GEOMETRY":
                out.setdefault(p.get("attribute_name"), []).append((where, n["name"]))
            elif n["type"] == "VERTEX_COLOR":
                out.setdefault(p.get("layer_name"), []).append((where, n["name"]))
            elif n["type"] == "GROUP" and n.get("group") and n["group"] not in seen:
                seen.add(n["group"])
                g = self.sc._group_caps.get(n["group"]) or self.caps.get("groups", n["group"])
                if g and g.get("tree"):
                    for k, v in self._reading(g["tree"], None, seen).items():
                        out.setdefault(k, []).extend(v)
        return out

    def _attribute_meshes(self, mats):
        """{mesh name: (an object, {attribute: [(material, node name)]})} (Breath._attribute_meshes)."""
        out = {}
        for o in self.sc.objects:
            if o.type != "MESH" or o.name in self.cast_objects or o.data is None or o.data.library is not None:
                continue
            reads = {}
            for s in o.material_slots:
                m = s.material
                if m is None or m.name not in mats or not m.use_nodes:
                    continue
                rec = m.lit if m.lit is not None else self.caps.get("materials", m.name)
                if rec is None or not rec.get("tree"):
                    continue
                for k, v in self._reading(rec["tree"], m.name, set()).items():
                    reads.setdefault(k, []).extend(v)
            if reads:
                ob, have = out.setdefault(o.data.name, (o, {}))
                have.update(reads)
        return out

    def _attr(self, ob, name):
        g = self.sc.geometry(ob, cache=True)
        got = g.attributes.get(name)
        if got is None:
            return None
        d = self.sc.mesh_dirs.get(ob.name)
        kind = None
        if d is not None:
            with open(os.path.join(d, "mesh.json"), encoding="utf-8") as fh:
                kind = next((a["data_type"] for a in json.load(fh).get("attributes") or () if a["name"] == name), None)
        if kind is None:
            raise NotModelled(f"breathe: attribute {name!r} of {ob.name!r}", "its data type is not known natively")
        return got[0], kind, np.asarray(got[1])

    def attributes(self, meshes, theirs):
        patch, differs = {}, {}
        for mname, (ob, reads) in meshes.items():
            d = theirs.get(mname)
            if d is None:
                continue
            for att, nodes in reads.items():
                if not att:
                    continue
                xa, xb = self._attr(ob, att), _dump_attr(d, att)
                if xa is None or xb is None:
                    continue
                if xa[:2] != xb[:2] or xa[2].shape != xb[2].shape:
                    self.fix(f"mesh {mname}: attribute {att}", "its kind or size differs between the builds")
                    continue
                if np.array_equal(xa[2], xb[2]):
                    continue
                if xa[2].dtype.kind != "f":
                    self.fix(f"mesh {mname}: attribute {att}", "whole numbers that differ")
                    continue
                differs[(mname, att)] = xb[2]
                patch.setdefault(att, {})
                for where, nn in nodes:
                    patch[att][(where, nn)] = (where, nn)
        if not patch:
            return
        for mname, (ob, reads) in meshes.items():
            for att in patch:
                if att not in reads:
                    continue
                xa = self._attr(ob, att)
                if xa is None:
                    continue
                vals = differs.get((mname, att), xa[2])
                self.sc.attribute(ob, att + SUFFIX, vals, domain=xa[0], kind=xa[1])
                if (mname, att) in differs:
                    self.n["attributes"] += 1
        for att, nodes in patch.items():
            for where, nn in nodes.values():
                if where is None:
                    raise NotModelled(f"breathe: attribute {att!r} read inside a node group",
                                      "a node group's graph is not breathed natively")
                ma = self.sc.materials[where]
                tree = self.own(ma)["tree"]
                n = _node(tree, nn)
                if n["type"] != "ATTRIBUTE":
                    raise NotModelled(f"breathe: material {where!r} node {nn!r}",
                                      "a vertex-colour read's crossfade (no recorded node record)")
                b = self._new(tree, "ShaderNodeAttribute", f"{nn}{SUFFIX}")
                b["props"]["attribute_type"] = n["props"]["attribute_type"]
                b["props"][READS[n["type"]]] = att + SUFFIX
                drives = []
                self.crossfade(ma, tree, n, b, drives)
                self._finish(ma, drives)

    # ---------------------------------------------------------------------------------------------- lights
    def light(self, la, lb, psc):
        sc = self.sc
        users = [o.name for o in sc.objects if o.type == "LIGHT" and o.data is not None and o.data.name == la.name]
        where = f"light {users[0] if users else la.name}"
        anim = self._animated(la)
        va, vb = _vals(la.color), _vals(lb.color)
        if _differ(va, vb):
            if "color" in anim:
                self.fix(where, "its colour is animated")
            else:
                self.drive_values(la, "color", True, va, vb, False)
        k = 1.0
        for name in users + [la.name]:
            f = BR.light_factor(self.sp, name)
            if f != 1.0:
                k = f
                break
        ea, eb = float(la.energy), float(lb.energy)
        ext = sc.ext("g6")
        driven = ext.driver(sc, la, "energy")
        keyed = sc.keys(la, "energy", 0) is not None
        changed = _differ(va, vb)
        if driven is not None:
            if k != 1.0:
                d = driven.driver
                if d.type != "SCRIPTED":
                    self.fix(where, "its strength is driven (not by an expression): no `lights` factor")
                else:
                    ext.extend_driver(sc, driven, [("mk_m", self.scene, f'["{PROP}"]')],
                                      f"({d.expression}) * lerp(1, {k:.9g}, mk_m)")
                    changed = True
        elif keyed or "energy" in anim:
            if not keyed:
                self.fix(where, "its strength is animated by NLA strips")
            else:
                from ..blender import keys as K
                e_a = sc.curve(la, "energy", 0, self.frames)
                e_b = psc.curve(lb, "energy", 0, self.frames) if psc.keys(lb, "energy", 0) is not None else None
                if e_b is None:
                    e_b = np.full(len(e_a), eb)
                if k != 1.0 or not np.allclose(e_a, e_b, atol=1e-6):
                    m = self.mixes
                    vals = (e_a + (e_b - e_a) * m) * (1.0 + (k - 1.0) * m)
                    K.set_fcurve(la, "energy", 0, self.frames, vals, interp="LINEAR")
                    changed = True
        elif abs(ea - eb) > 1e-7 or k != 1.0:
            expr = BR.number_expr(ea, eb, VAR) if abs(ea - eb) > 1e-7 else f"{ea:.9g}"
            if k != 1.0:
                expr = f"{expr} * lerp(1, {k:.9g}, {VAR})"
            self.drive(la, "energy", None, expr)
            changed = True
        if changed:
            self.n["lights"] += 1


if __name__ == "__main__":
    main()
