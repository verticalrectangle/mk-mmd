"""The bake stage through the native bake (docs/native_build.md: "The Blender backend's bake through the assembler"):
`mk build` (`--baker native`, the CLI's default) writes the bake folder with `mkmmd.native.bake.assemble`, the one
native bake path of both backends, instead of Blender's frame walk (bake.py, `--baker blender`: the reference the
bed compares against, and the fallback when the native bake refuses a scene).

After the stages Blender writes a WHOLE-SCENE CAPTURE, a part folder whose content is the built scene (`<out>.native/
capture/`, the work folder beside the bake):

  part.json      kind "scene", every object of the scene, `meshes` {object: "meshes/NNN"} (a mesh shared by objects
                 with the same vertex groups is dumped once), materials by name, nothing renamed
  scene/         the scene file (scene_dump): the part's fragment IS the scene the assembler reads
  meshes/NNN/    mesh_dump of each mesh (what `mkr-rig bake --meshes` and `--clip` read)
  lit.json, lit.bin, images/   part_dump.lit of every object (the bake's static capture by bake_lit's functions),
                 with the ribbons' node groups (`mk_ribbon_*`: the walk's ribbon maker reads its constants off them)
  blender/       what only Blender computes today, in the borrowed bake's own format (the assembler's `borrow`):
                 bake.json {lit: {view, film, render, eevee, world, meshes: the bend fit's records}, workbench,
                 looks: {lut}}, lit.bin (the bend fit's arrays), view_lut.bin, looks_lut.bin; no scene.glb (the site
                 and mk render write it when they need it: `glb`)

then runs `assemble(capture/scene, [capture], <out>.native/bake, borrow=capture/blender, maps=[{}], handed=nothing,
clip=...)` as a SUBPROCESS of the stage in mk's own Python (`ctx.python`): the clip search's keys it answers
(`mkr-rig bake --clip`: clip.json, clip.reach.npz) are keyed on the cameras and the .blend saved with them while
Blender is still up, as the clip stage left to Blender's walk does; the assembler runs in mk's Python, not
Blender's 3.11. mkr-rig is found by the native build's one rule (`mkmmd.native.rig`: MK_RIG_LIB, else the
repository's mkr/target/release/; the binary beside the library), inherited through the environment.

The bend fit (v) runs here, as Blender's bake runs it (`Lit._fit`, its store and its prior from the bake it
replaces), on Blender's deformed meshes on the 8 fit frames: BendFit's native fit (skin + meshcache normals) takes
its place in the assembler; then `blender/` holds only the scene-level captures, which Schema's scene settings and
the LUT part replace. The self-check (`lit.check`) is not run here (null, as in the native build): BendFit's.

`Refused` (a pre-check, or the assembler's AssembleError) sends the stage to Blender's walk, logged with the reason.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REFUSED_EXIT = 3          # the runner's exit code for the assembler's AssembleError: the walk's work, not a failure
RUNNER = """
import json, resource, sys
from mkmmd.native import bake as NB, build as NBD
job = json.load(open(sys.argv[1], encoding="utf-8"))
log = lambda *a: print(*a, file=sys.stderr, flush=True)
try:
    rep = NBD.bake_folder(job["scene"], job["out"], project=job["project"], cache=job["cache"],
                          merged=list(zip(job["parts"], job["maps"])), clip=job["clip"], handed=job["handed"],
                          bend=job["bend"], borrow=job["borrow"], log=log)
except NB.AssembleError as e:
    print(str(e), file=sys.stderr)
    sys.exit(%d)
cpu = lambda who: round(sum(resource.getrusage(who)[:2]), 2)
rep["cpu"] = {"assemble": cpu(resource.RUSAGE_SELF), "mkr-rig": cpu(resource.RUSAGE_CHILDREN)}
with open(job["report"], "w", encoding="utf-8") as fh:
    json.dump(rep, fh, default=str, ensure_ascii=False)
""" % REFUSED_EXIT


class _Clock:
    """Wall and CPU seconds (this process's, every thread) of named parts: `with clock("name"): ...`."""

    def __init__(self):
        self.wall, self.cpu = {}, {}

    def __call__(self, name):
        import contextlib

        @contextlib.contextmanager
        def part():
            w, c = time.perf_counter(), time.process_time()
            try:
                yield
            finally:
                self.wall[name] = self.wall.get(name, 0.0) + time.perf_counter() - w
                self.cpu[name] = self.cpu.get(name, 0.0) + time.process_time() - c
        return part()


class Refused(RuntimeError):
    """The native bake cannot write this scene's bake (why): Blender's walk does."""


# ================================================================================================= the plan (no bpy)
def mesh_plan(objects):
    """Which mesh dumps the capture writes. `objects`: [(name, type, mesh data name, vertex group names)] in the
    scene's order. Answers ({object: "meshes/NNN"} for every mesh object, [(object, "meshes/NNN")] the dumps to
    write): an object whose mesh an earlier object holds with the same vertex group names shares its dump (the dump's
    group indices are the object's)."""
    where, dumps, first = {}, [], {}
    for name, typ, data, groups in objects:
        if typ != "MESH":
            continue
        key = (data, tuple(groups))
        rel = first.get(key)
        if rel is None:
            rel = first[key] = f"meshes/{len(dumps):03d}"
            dumps.append((name, rel))
        where[name] = rel
    return where, dumps


def fit_frames(n):
    """The clip's frame indices Blender's bake checks itself on and fits the bend on (bake_lit.Lit): (check, fit)."""
    check = sorted({0, n // 2, n - 1})
    fit = sorted({int(round(x)) for x in np.linspace(0, n - 1, 10)[1:-1]} - set(check))
    return check, fit


def part_meta(name, objects, meshes, fmt):
    """part.json of the whole-scene capture: a part of kind "scene" whose names are the scene's."""
    return {"format": fmt, "kind": "scene", "name": name, "key": None, "code_reach": None, "root": None,
            "objects": list(objects), "meshes": dict(meshes), "materials": "by_name", "renamed": {}, "order": {},
            "returns": None, "card": None, "report": None}


def assemble_job(work, project, cache, clip):
    """The arguments of THE native bake (`mkmmd.native.build.bake_folder`, the native build's own) for the capture in
    `work` (`<out>.native/`): scene, parts and their maps, out, borrow, handed, cache, clip (the clip stage's search:
    `mkr-rig bake --clip`), bend (False: the fit Blender made here, read from borrow; BendFit's native `mkr-rig
    bend` when it is True), and where its report goes."""
    cap = os.path.join(work, "capture")
    return {"scene": os.path.join(cap, "scene"), "parts": [cap], "out": os.path.join(work, "bake"),
            "project": project, "cache": cache, "borrow": os.path.join(cap, "blender"), "maps": [{}],
            "handed": {"meshes": [], "materials": []}, "clip": bool(clip), "bend": False,
            "report": os.path.join(work, "assemble.json")}


def work_dir(out_dir):
    """The native bake's work folder beside the bake `out_dir`."""
    return out_dir + ".native"


# ================================================================================================= in Blender
def refusals(sc):
    """What the native bake does not write (the assembler's refusals that are cheap to see before the capture)."""
    out = []
    if any("mk_screen" in o.keys() for o in sc.objects):
        out.append("screen type")
    rings = (json.loads(sc.get("mk_rings") or "{}") or {}).get("rings") or []
    if any(r["center"]["mode"] != "frame" for r in rings):
        out.append("point rings")
    if (json.loads(sc.get("mk_look_spans") or "{}") or {}).get("spans"):
        out.append("[[look.span]]s (a view LUT per span, captured on the frames they show)")
    return out


def capture(ctx, sc, cap, out_dir, clock):
    """Write the whole-scene capture into `cap` (module docstring), its parts timed on `clock` (_Clock)."""
    import bpy
    from .. import mesh_dump as MD
    from .. import part_dump as PD
    from .. import scene_dump as SD
    shutil.rmtree(cap, ignore_errors=True)
    os.makedirs(cap)
    sc.frame_set(ctx.frame0)                       # the export frame, as Blender's bake captures on it
    with clock("scene"):
        SD.dump(os.path.join(cap, "scene"))
    with clock("meshes"):
        objs = list(sc.objects)
        where, dumps = mesh_plan([(o.name, o.type, o.data.name if o.type == "MESH" else None,
                                   [g.name for g in o.vertex_groups] if o.type == "MESH" else ()) for o in objs])
        for name, rel in dumps:
            MD.dump(bpy.data.objects[name], os.path.join(cap, rel))
    with clock("lit"):                             # with the ribbons' node groups, as their parts hold them natively
        lit = PD.lit(objs, cap, node_groups=[md.node_group for o in objs for md in o.modifiers if md.type == "NODES"
                                             and md.node_group is not None
                                             and md.node_group.name.startswith("mk_ribbon_")])
    PD.write_meta(cap, part_meta(os.path.splitext(os.path.basename(bpy.data.filepath))[0],
                                 [o.name for o in objs], where, PD.FORMAT))
    blender = os.path.join(cap, "blender")
    os.makedirs(blender)
    with clock("scene_level"):
        doc = scene_level(sc, blender, lit)
    doc["lit"]["meshes"] = bends(ctx, sc, cap, blender, lit, out_dir, clock)
    with open(os.path.join(blender, "bake.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)


def scene_level(sc, dest, lit):
    """The scene-level captures (vi) as Blender's bake writes them (bake_lit.view, bake.standard_view, Lit.finish's
    film/render/eevee, Lit.capture's world, bake._workbench), the LUT files into `dest`: the borrowed bake's records."""
    from . import bake as BK
    from . import bake_lit as BL
    used = {"groups": set(), "images": set(), "objects": set()}
    w, world = sc.world, None
    if w is not None:
        world = {"name": w.name, "use_nodes": w.use_nodes, "color": list(w.color),
                 "props": BL._props(w, skip=BL._skip("id") | {"node_tree", "preview", "cycles", "cycles_visibility",
                                                               "light_settings", "mist_settings"}),
                 "visibility": {k: getattr(w.cycles_visibility, k)
                                for k in ("camera", "diffuse", "glossy", "transmission", "shadow", "scatter")},
                 "tree": BL.graph(w.node_tree, used) if w.use_nodes and w.node_tree else None, "anim": [],
                 "keyed": BL._keyed("world", w, w.node_tree)}
        missing = sorted((used["groups"] - set(lit["groups"])) | (used["images"] - set(lit["images"])))
        if missing:
            raise Refused(f"the world's graph uses node groups or images no object's material does: {missing}")
    view = BL.view(sc, dest)
    return {"lit": {"view": view, "film": {"filter_size": sc.render.filter_size,
                                           "transparent": sc.render.film_transparent},
                    "render": BL._props(sc.render, skip={"filepath"}), "eevee": BL._props(sc.eevee), "world": world,
                    "meshes": [], "materials": {}, "groups": {}, "images": {}},
            "workbench": BK._workbench(sc), "looks": {"lut": BK.standard_view(sc, dest)}, "nodes": [], "by_frame": []}


class _Fitter:
    """bake_lit.Lit's bend fit (its store, its prior from the bake this one replaces), without the rest of Lit."""

    def __init__(self, ctx, last):
        from ... import cache as CA
        from . import bake_lit as BL
        self.store = CA.Cache(ctx.cache) if getattr(ctx, "cache", None) else None
        self.bend_code = None
        self.last, self.last_bends = last, None
        self._fit = BL.Lit._fit.__get__(self)
        self._bend_prior = BL.Lit._bend_prior.__get__(self)
        self._last_bends = BL.Lit._last_bends.__get__(self)


def _bending(sc, lit):
    """The meshes Blender's bake fits: drawn (bake_lit.Lit's watch list), baked whole, bending (skinned or
    shape-keyed: the capture split them by their fans), with a geometry: [(object, capture record)]."""
    import bpy
    from .. import looks_build as LB
    from . import bake_lit as BL
    enabled = BL._enabled(bpy.context.view_layer)
    out = []
    for rec in lit["meshes"]:
        g = rec.get("geom")
        if g is None or g.get("bend_static") is None or rec["kind"] == "by_frame":
            continue
        o = bpy.data.objects[rec["name"]]
        if o.name not in enabled or "mk_screen" in o.keys() or not (LB.renders(o) or "mk_aspect" in o.keys()):
            continue
        if o.particle_systems and not any(ps.settings.use_render_emitter for ps in o.particle_systems):
            continue
        out.append((o, rec))
    return out


def bends(ctx, sc, cap, dest, lit, out_dir, clock):
    """The bend fit of every bending mesh (bake_lit.Lit._capture_track's), Blender's deformed meshes on the fit frames
    read by frame changes (`clock`'s "fit_frames"), fitted ("fit") and written as Lit.finish writes it into
    `dest`/lit.bin: the lit mesh records holding it."""
    import bpy
    from .. import freeze as FRZ
    from . import bake_lit as BL
    tracks = _bending(sc, lit)
    n = int(round(ctx.duration * ctx.fps))
    _, fit_k = fit_frames(n)
    w0, c0 = time.perf_counter(), time.process_time()
    shapes = {o.name: [] for o, _ in tracks}
    wins = FRZ.windows(sc)
    try:
        for k in fit_k if tracks else ():
            FRZ.frame_set(sc, ctx.frame0 + k, wins)
            dg = bpy.context.evaluated_depsgraph_get()
            for o, _ in tracks:
                ev = o.evaluated_get(dg)
                me = ev.to_mesh()
                try:
                    co = BL._get(me.vertices, "co", len(me.vertices), 3).astype(float)
                    cn = BL._get(me.corner_normals, "vector", len(me.loops), 3).astype(float)
                finally:
                    ev.to_mesh_clear()
                shapes[o.name].append((co, cn))
    finally:
        FRZ.release()
    sc.frame_set(ctx.frame0)
    clock.wall["fit_frames"], clock.cpu["fit_frames"] = time.perf_counter() - w0, time.process_time() - c0
    w0, c0 = time.perf_counter(), time.process_time()
    mm = np.memmap(os.path.join(cap, "lit.bin"), np.uint8, "r") if os.path.getsize(os.path.join(cap, "lit.bin")) \
        else np.zeros(0, np.uint8)

    def u32(at, count):
        return np.frombuffer(mm, "<u4", count, at).astype(np.int64)
    fitter = _Fitter(ctx, out_dir)
    blob = BL._Blob(os.path.join(dest, "lit.bin"))
    recs = []
    for o, rec in tracks:
        me, g = o.data, rec["geom"]
        nv, nl, nface = len(me.vertices), len(me.loops), len(me.polygons)
        ns = g["vertices"]
        src = u32(g["src"], ns).astype(np.int32)      # _geom's dtype: the fit's store key is Blender's bake's
        corner = u32(g["corner"], g["corners"])
        tri_loops = u32(g["tri_loops"], 3 * g["triangles"]["count"]).reshape(-1, 3)
        cv = BL._get(me.loops, "vertex_index", nl, 1, np.int32)
        tot = BL._get(me.polygons, "loop_total", nface, 1, np.int32)
        cpoly = np.repeat(np.arange(nface, dtype=np.int32), tot)
        fan, nfan, smooth_e, cnext, cprev, ce = BL._fans(me, cv, cpoly)
        b = fitter._fit(o.name, src, (BL._get(me.vertices, "co", nv, 3).astype(float),
                                      BL._get(me.corner_normals, "vector", nl, 3), cv, ce, cpoly, nface, fan, nfan,
                                      smooth_e, cnext, cprev, shapes[o.name]))
        anyv = np.zeros(nv, np.int64)
        anyv[src] = np.arange(ns)
        per = np.zeros((ns, 3))
        per[corner] = np.stack([fan, b["alpha"], b["beta"]], 1)
        tri_face = cpoly[tri_loops[:, 0]]

        def csr(keys, count):
            return np.r_[0, np.cumsum(np.bincount(keys, minlength=count))]
        parts = {"center": anyv[b["vertex"]], "ref": anyv[b["ref"]], "other": anyv[b["other"]],
                 "corners": (csr(fan, nfan), np.stack([cpoly, anyv[cv[cprev]], anyv[cv[cnext]]],
                                                      1)[np.argsort(fan, kind="stable")].ravel()),
                 "edges": (csr(b["edge_fan"], nfan), anyv[b["edge_far"]]),
                 "faces": (csr(tri_face, nface), np.argsort(tri_face, kind="stable"))}
        attrs = {"fan": {"offset": blob.put(per[:, 0].astype(np.int64), "u32"), "comp": 1, "type": "u32"},
                 "bend": {"offset": blob.put(per[:, 1:], "f32"), "comp": 2, "type": "f32"}}
        bend = {"fans": len(parts["center"]), **{k: blob.put(parts[k], "u32") for k in ("center", "ref", "other")},
                **{k: {"count": len(parts[k][0]) - 1, "offsets": blob.put(parts[k][0], "u32"),
                       "items": blob.put(parts[k][1], "u32"), "size": len(parts[k][1])}
                   for k in ("corners", "edges", "faces")}}
        recs.append({"name": o.name, "materials": rec["materials"], "vertices": ns, "attributes": attrs,
                     "bend": bend})
    blob.close()
    clock.wall["fit"], clock.cpu["fit"] = time.perf_counter() - w0, time.process_time() - c0
    return recs


def _run_assemble(ctx, job, work):
    """The assembler in mk's Python (RUNNER), its report; Refused for its AssembleError."""
    if not ctx.python:
        raise Refused("no mk Python to run the assembler in (the job's config names none)")
    path = os.path.join(work, "assemble_job.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(job, fh, ensure_ascii=False)
    env = dict(os.environ)
    env["PYTHONPATH"] = PKG_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    r = subprocess.run([ctx.python, "-c", RUNNER, path], env=env, capture_output=True, text=True)
    if r.returncode == REFUSED_EXIT:
        raise Refused(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "the assembler refused")
    if r.returncode:
        raise Refused(f"the assembler failed ({r.returncode}): {r.stderr.strip()[-2000:]}")
    with open(job["report"], encoding="utf-8") as fh:
        return json.load(fh)


class _Keys:
    """The clip search's keys (clip.json: `Clip.key`'s F-curves) as bake._clipped keys a Clip."""

    def __init__(self, doc):
        self.doc = doc

    def key(self):
        import bpy
        from .. import keys as K
        for k in self.doc["keys"]:
            coll, name = k["owner"]
            K.set_fcurve(getattr(bpy.data, coll)[name], k["path"], k["index"], k["frames"], k["values"],
                         interp=k["interp"])
        return self.doc.get("report") or {}


def bake(ctx, out_dir):
    """The bake folder `out_dir` by the native assembler on a whole-scene capture (module docstring); Refused when it
    cannot. Answers the stage's report."""
    import bpy
    from . import bake as BK
    from . import clip as CL
    t0 = time.time()
    sc = bpy.context.scene
    why = refusals(sc)
    if why:
        raise Refused(", ".join(why))
    work = work_dir(out_dir)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    clip = ctx.clip is not None                    # the clip stage left its search to the bake
    clock = _Clock()
    try:
        capture(ctx, sc, os.path.join(work, "capture"), out_dir, clock)
        ctx.log("bake: native: whole-scene capture", {k: round(v, 2) for k, v in clock.wall.items()})
        job = assemble_job(work, ctx.root, ctx.cache, clip)
        import resource
        before = sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
        with clock("assemble"):
            rep = _run_assemble(ctx, job, work)
        clock.cpu["assemble"] = sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]) - before   # its process's
        clip_rep = None
        if clip:
            with clock("clip_keys"):
                keys = _Keys({"keys": rep["clip_keys"], "report": rep.get("clip_report")})
                BK._clipped(ctx, keys)             # keyed, the .blend saved again with them on frame0
                clip_rep = keys.doc.get("report") or {}
                ctx.clip.report.update(clip_rep)
                reach = rep.get("clip_reach")
                ctx.clip_reach = CL.Reach.kept(reach, ()) if reach and os.path.exists(reach) else None
                ctx.clip = None
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(job["out"], out_dir)
        os.utime(os.path.join(out_dir, "bake.json"))   # newer than the .blend the clip's keys saved: not stale
    finally:
        if not os.environ.get("MK_KEEP_JOBS"):
            shutil.rmtree(work, ignore_errors=True)
    with open(os.path.join(out_dir, "bake.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    report = {"out": out_dir, "baker": "native", "frames": doc["frames"], "meshes": len(doc["nodes"]),
              "by_frame": len(doc["by_frame"]), "armatures": len(doc["armatures"]), "cameras": len(doc["cameras"]),
              "bin_mb": round(os.path.getsize(os.path.join(out_dir, "bake.bin")) / 1e6, 1),
              "wall_seconds": {k: round(v, 2) for k, v in clock.wall.items()},
              "cpu_seconds": {k: round(v, 2) for k, v in clock.cpu.items()},
              "assemble": {"wall": rep.get("times"), "cpu": rep.get("cpu")},
              "borrowed": sorted(rep.get("borrowed") or {}),
              "seconds": round(time.time() - t0, 1)}
    if clip_rep is not None:
        report["clip"] = clip_rep
    ctx.log("bake", report)
    return report

def recamera(ctx, out_dir, cams):
    """bake.recamera's work through the native bake: the cameras `cams` made again on the built scene (recamera.py).
    A whole build's clip ranges are mkr-rig's search (`bake --clip`, on the native evaluator's meshes), not Blender's
    (to a float32 step apart), so the bake is written again by `bake` with that search in it, which keys every shot
    camera's clip_start from it and saves the .blend: the folder and the keys are the whole build's, to the bit.
    Refused as `bake`."""
    import bpy
    from . import clip as CL
    clip = CL.Clip(ctx, bpy.context.scene) if "clip" in ctx.stages else None
    ctx.clip = clip if clip is not None and clip.live else None   # as the clip stage leaves it to the bake
    try:
        return bake(ctx, out_dir)
    finally:
        ctx.clip = None



def write_glb(bake_dir, out):
    """scene.glb of the bake `bake_dir` from the saved scene Blender has open (the .blend the bake is beside), as
    Blender's bake writes it (bake.export_glb on frame0): the meshes bake.json's `nodes` place, with the armatures of
    its `armatures`. Answers {out, meshes}."""
    import bpy
    from . import bake as BK
    with open(os.path.join(bake_dir, "bake.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    sc = bpy.context.scene
    missing = [e["name"] for e in doc["nodes"] + doc["armatures"] if e["name"] not in bpy.data.objects]
    if missing:
        raise RuntimeError(f"the saved scene is not the bake's: no object {missing[:5]}")
    keep = [bpy.data.objects[e["name"]] for e in doc["nodes"]]
    sc.frame_set(doc["frame0"])
    BK.export_glb(keep, [bpy.data.objects[e["name"]] for e in doc["armatures"]], out, print)
    return {"out": out, "meshes": len(keep)}
