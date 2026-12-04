"""sample: posed data over frames into one .npz, for checks and solvers (they never touch bpy).

args:
  frames      [int]                          Blender frames (sorted, unique)
  out         path of the .npz to write
  bones       {armature or "": [bone, ...]}  Blender, semantic or PMX names; "" = the scene's only MMD armature
  families    {armature or "": [family]}     add every bone whose name classifies into these families
  objects     [object name]
  exprs       [expression]                   `mk q` expressions, numeric results only
  camera      bool                           the active camera per frame (markers respected) + its intrinsics
  colliders   [spec]                         scene collision shapes to resolve (docs/design.md: Colliders)
  meshes      [{objects, prop, exclude, frame}]   evaluated geometry, world space, once per request at its own frame
                                             (frame null: as the scene stands): `objects` by name plus what a render shows
                                             under the prop root(s) `prop` (a name or a list; no colliders, no hidden
                                             objects, no characters), minus `exclude` (names or fnmatch patterns)
  skins       [{armature, regions: {name: {bones, stop}}}]   the skinned meshes an armature deforms (S.model_meshes; a
                                             mesh a cloth or soft-body modifier moves is left out), on every frame: the
                                             vertices whose heaviest bone weight is a bone of a region (its `bones` and
                                             their descendants short of its `stop` bones, the chains a family names left
                                             out: what a sim moves) and every triangle that has such a vertex
npz keys: frames; per armature index a: bone_world_a (F,n,4,4) posed world matrices, bone_rest_a (n,4,4) rest
matrices (armature space), arm_world_a (F,4,4); obj_world (F,m,4,4); obj_bbox (F,m,2,3) the world bounds (min, max) of
each object's evaluated geometry (zeros when it has none on that frame), `objects` holding names or fnmatch patterns
(`words_*`, expanded to the matching names in name order); expr_i (F,...); the active camera: cam_world (F,4,4),
cam_lens, cam_sensor (F,2), cam_shift (F,2), cam_clip (F,2), cam_fisheye (F,3): (projection code, lens mm, field radians)
of a fisheye (mkmmd.core.fisheye.CODES; 0: not a fisheye, -1: a panoramic camera mk does not project, its reason in the
reply's camera `fisheye_errors`); each output's own camera of the shot in the cut (the project's outputs; the reply's
camera `outputs` and per frame `output_names`): the same as cam_out_world (F,O,4,4) ... cam_out_fisheye (F,O,3); per mesh
request k: mesh_v_k (n,3) vertices, mesh_t_k (m,3) triangle corners (indices into mesh_v_k), mesh_o_k (m,) index of the
owning object in the reply's meshes[k].objects; per skin request k: skin_r_k (n,3) the vertices at rest and skin_v_k
(F,n,3) posed (float32, the armature's space), skin_t_k (m,3) the triangles (indices into them), skin_g_k (n,) the
region of each vertex (index into the reply's skins[k].regions; -1 a vertex of a kept triangle outside them), skin_b_k
(n,) its heaviest bone (into skins[k].bones), skin_o_k (n,) its object (into skins[k].objects). The JSON reply names
everything."""
import json
from fnmatch import fnmatchcase

import bpy
import numpy as np

from ..core import families as FAM
from ..core import fisheye as FE
from . import fisheye as FEB
from . import scene as S
from .ops_core import _namespace
from .runtime import CTX, op
from .scene_shapes import GEOMETRY, render_meshes, resolve_collider


def _mat(m):
    return np.array([list(r) for r in m], float)


CAMERA = {"world": (4, 4), "lens": (), "sensor": (2,), "shift": (2,), "clip": (2,), "fisheye": (3,)}   # sampled per camera


def _camera_into(out, prefix, at, ob, dg, errors):
    """Write camera object `ob` as `dg` evaluates it into the arrays <prefix>_world ... <prefix>_fisheye (CAMERA) at
    index `at`; a panoramic camera mk does not project gets fisheye code -1 and its reason in `errors`."""
    ce = ob.evaluated_get(dg)
    d = ce.data
    out[prefix + "_world"][at] = _mat(ce.matrix_world)
    out[prefix + "_lens"][at] = d.lens if d.type == "PERSP" else 0.0
    out[prefix + "_sensor"][at] = (d.sensor_width, d.sensor_height)
    out[prefix + "_shift"][at] = (d.shift_x, d.shift_y)
    out[prefix + "_clip"][at] = (d.clip_start, d.clip_end)
    try:
        lens = FE.params(FEB.fields(d))
    except FE.FisheyeError as e:
        errors[ob.name] = str(e)
        out[prefix + "_fisheye"][at] = (-1.0, 0.0, 0.0)
        return
    if lens is not None:
        out[prefix + "_fisheye"][at] = (FE.CODES[lens[0]], lens[1], lens[2])


def _arm(name):
    return S.find_armature(name or None)


# ---------------------------------------------------------------- skinned meshes, frame by frame
SIMULATED = {"CLOTH", "SOFT_BODY"}          # modifiers that move a mesh on their own: a sim's motion, not the skin's


def _resolve_bones(arm, names):
    """Blender names of `names` (Blender, semantic or PMX); a '?' name the model lacks is skipped."""
    out = []
    for n in names:
        try:
            out.append(S.resolve_bone(arm, n[1:] if n.startswith("?") else n))
        except KeyError:
            if not n.startswith("?"):
                raise
    return out


def _region_bones(arm, spec):
    """Blender names of one skin region: its `bones` and their descendants, short of its `stop` bones (each with all
    under it) and of the chains a family names (hair, a skirt, a sleeve's chain: what a sim moves)."""
    stop, bones, out = set(_resolve_bones(arm, spec.get("stop") or [])), arm.data.bones, []
    todo = _resolve_bones(arm, spec["bones"])
    while todo:
        b = bones[todo.pop()]
        if b.name in stop or b.name in out or FAM.classify(b.name, S.name_j(arm.pose.bones[b.name])) != "other":
            continue
        out.append(b.name)
        todo += [c.name for c in b.children]
    return out


class _Skin:
    """One skin request (module docstring: skins), its vertices at rest found once and posed filled frame by frame. A mesh
    whose modifiers change its vertex count cannot be compared with its rest vertex by vertex: it is left out and named
    in `skipped`, as one a cloth or soft-body modifier moves is."""

    def __init__(self, spec, n_frames):
        arm = self.arm = _arm(spec.get("armature"))
        self.regions = list(spec["regions"])
        self.region_bones = {r: _region_bones(arm, spec["regions"][r]) for r in self.regions}
        of = {b: k for k, r in enumerate(self.regions) for b in self.region_bones[r]}
        bones = set(arm.data.bones.keys())
        inv = np.linalg.inv(_mat(arm.matrix_world))
        dg = bpy.context.evaluated_depsgraph_get()
        self.parts, self.objects, self.bones, self.skipped = [], [], [], {}
        index_of = {}
        rest, tris, region, top_bone, owner, off = [], [], [], [], [], 0
        for ob in S.model_meshes(arm):
            sim = [md.type for md in ob.modifiers if md.type in SIMULATED]
            if sim:
                self.skipped[ob.name] = f"a {sim[0].lower().replace('_', ' ')} modifier moves it"
                continue
            me, groups = ob.data, [g.name for g in ob.vertex_groups]
            n = len(me.vertices)
            oe = ob.evaluated_get(dg)
            n_eval = len(oe.to_mesh().vertices)
            oe.to_mesh_clear()
            if n_eval != n:
                self.skipped[ob.name] = f"its modifiers make {n_eval} vertices of its {n}"
                continue
            top = np.full(n, -1)
            for v in me.vertices:                                   # the heaviest bone (not mmd_tools' own groups)
                best = 0.0
                for g in v.groups:
                    if g.weight > best and g.group < len(groups) and groups[g.group] in bones:
                        best, top[v.index] = g.weight, g.group
            reg = np.array([of.get(groups[g], -1) if g >= 0 else -1 for g in top], int)
            if not (reg >= 0).any():
                continue
            me.calc_loop_triangles()
            T = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", T)
            T = T.reshape(-1, 3)
            T = T[(reg[T] >= 0).any(1)]
            used = np.unique(T)
            index = np.full(n, -1, np.int64)
            index[used] = np.arange(len(used)) + off
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            M = inv @ _mat(ob.matrix_world)
            rest.append(co.reshape(-1, 3)[used] @ M[:3, :3].T + M[:3, 3])
            tris.append(index[T])
            region.append(reg[used])
            for g in top[used]:
                if g >= 0 and groups[g] not in index_of:
                    index_of[groups[g]] = len(self.bones)
                    self.bones.append(groups[g])
            top_bone.append(np.array([index_of[groups[g]] if g >= 0 else -1 for g in top[used]], int))
            owner.append(np.full(len(used), len(self.objects), int))
            self.parts.append((ob, n, used, off))
            self.objects.append(ob.name)
            off += len(used)
        cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)            # noqa: E731
        self.rest, self.tris = cat(rest, (0, 3)), cat(tris, (0, 3))
        self.region, self.top, self.owner = cat(region, 0), cat(top_bone, 0), cat(owner, 0)
        self.posed = np.zeros((n_frames, off, 3), np.float32)

    def read(self, i, dg):
        """Frame i's posed vertices (the depsgraph `dg` evaluated there); NaN where a modifier changed the vertex count."""
        inv = np.linalg.inv(_mat(self.arm.evaluated_get(dg).matrix_world))
        for ob, n, used, off in self.parts:
            oe = ob.evaluated_get(dg)
            me = oe.to_mesh()
            try:
                co = np.empty(n * 3, np.float32)
                same = len(me.vertices) == n
                if same:
                    me.vertices.foreach_get("co", co)
            finally:
                oe.to_mesh_clear()
            if not same:
                self.posed[i, off:off + len(used)] = np.nan
                continue
            M = inv @ _mat(oe.matrix_world)
            self.posed[i, off:off + len(used)] = co.reshape(-1, 3)[used] @ M[:3, :3].T + M[:3, 3]

    def save(self, out, k):
        out[f"skin_r_{k}"] = self.rest.astype(np.float32)
        out[f"skin_v_{k}"] = self.posed
        out[f"skin_t_{k}"] = self.tris.astype(np.int32)
        out[f"skin_g_{k}"] = self.region.astype(np.int16)
        out[f"skin_b_{k}"] = self.top.astype(np.int32)
        out[f"skin_o_{k}"] = self.owner.astype(np.int16)
        return {"armature": self.arm.name, "regions": self.regions, "region_bones": self.region_bones,
                "objects": self.objects, "bones": self.bones, "skipped": self.skipped}


@op("sample")
def sample(args):
    frames = [int(f) for f in args["frames"]]
    sc = bpy.context.scene
    default_arm = args.get("armature")
    resolved_specs = [resolve_collider(spec, default_arm) for spec in args.get("colliders", [])]
    items = [it for group in resolved_specs for it in group]
    want_bones = {k: list(v) for k, v in (args.get("bones") or {}).items()}
    fam_sel = {}
    for arm_name, fams in (args.get("families") or {}).items():
        arm = _arm(arm_name)
        fam_sel[arm_name] = {f: [] for f in fams}
        for pb in arm.pose.bones:
            f = FAM.classify(pb.name, S.name_j(pb))
            if f in fams:
                fam_sel[arm_name][f].append(pb.name)
                want_bones.setdefault(arm_name, []).append(pb.name)
    objects = []
    for n in args.get("objects", []):                   # a name, or an fnmatch pattern: every object it matches, by name
        if any(ch in n for ch in "*?["):
            objects += sorted(o.name for o in bpy.data.objects if fnmatchcase(o.name, n))
        else:
            objects.append(n)
    objects = list(dict.fromkeys(objects))
    for it in items:
        kind, owner, name = it["source"]
        if kind == "bone":
            want_bones.setdefault(owner, []).append(name)
        elif kind == "object" and name not in objects:
            objects.append(name)
    arms, meta_b = [], {}
    for k, (arm_name, names) in enumerate(want_bones.items()):
        arm = _arm(arm_name)
        resolved = {}
        for n in names:                                  # "?name": optional, skipped when the model lacks it
            try:
                resolved[n] = S.resolve_bone(arm, n[1:] if n.startswith("?") else n)
            except KeyError:
                if not n.startswith("?"):
                    raise
        res = list(dict.fromkeys(resolved.values()))
        arms.append((arm, res))
        B = arm.data.bones
        meta_b[arm_name] = {"index": k, "armature": arm.name, "names": res, "resolved": resolved,
                            "families": fam_sel.get(arm_name, {}),
                            "jp": [S.name_j(arm.pose.bones[n]) for n in res],
                            "parent": [B[n].parent.name if B[n].parent else None for n in res],
                            "length": [B[n].length for n in res],
                            "children": [[c.name for c in B[n].children] for n in res],
                            "scale": list(arm.matrix_world.to_scale())}
    exprs = args.get("exprs", [])
    ns = _namespace(default_arm) if exprs else None
    codes = [compile(e, "<mk sample>", "eval") for e in exprs]
    F = len(frames)
    out = {"frames": np.array(frames)}
    meshes = render_meshes(args.get("meshes") or [], out)
    skins = [_Skin(spec, F) for spec in args.get("skins") or []]
    for k, (arm, names) in enumerate(arms):
        out[f"bone_world_{k}"] = np.zeros((F, len(names), 4, 4))
        out[f"bone_rest_{k}"] = np.array([_mat(arm.data.bones[n].matrix_local) for n in names]).reshape(-1, 4, 4)
        out[f"arm_world_{k}"] = np.zeros((F, 4, 4))
    out["obj_world"] = np.zeros((F, len(objects), 4, 4))
    out["obj_bbox"] = np.zeros((F, len(objects), 2, 3))      # world bounds of the evaluated geometry (0, 0: none)
    expr_vals = [[] for _ in exprs]
    want_cam = bool(args.get("camera"))
    cam_names, out_names = [], []
    proj = CTX["project"] or {}
    outs = [o["name"] for o in proj.get("outputs") or []]
    if want_cam:
        for k, shape in CAMERA.items():
            out[f"cam_{k}"] = np.zeros((F,) + shape)
            if outs:
                out[f"cam_out_{k}"] = np.zeros((F, len(outs)) + shape)
    by_cam = {c: e["cameras"] for e in S.shot_table(sc) for c in e["cameras"].values()} if want_cam else {}
    fish_errors = {}
    for i, f in enumerate(frames):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for k, (arm, names) in enumerate(arms):
            ae = arm.evaluated_get(dg)
            mw = ae.matrix_world
            out[f"arm_world_{k}"][i] = _mat(mw)
            for j, n in enumerate(names):
                out[f"bone_world_{k}"][i, j] = _mat(mw @ ae.pose.bones[n].matrix)
        for sk in skins:
            sk.read(i, dg)
        for j, n in enumerate(objects):
            ev = bpy.data.objects[n].evaluated_get(dg)
            out["obj_world"][i, j] = _mat(ev.matrix_world)
            corners = np.array([list(c) for c in ev.bound_box]) if ev.type in GEOMETRY else np.zeros((0, 3))
            if len(corners) and np.ptp(corners, axis=0).max() > 1e-9:
                w = corners @ out["obj_world"][i, j, :3, :3].T + out["obj_world"][i, j, :3, 3]
                out["obj_bbox"][i, j] = (w.min(0), w.max(0))
        if codes:
            ns["frame"] = f
            ns["t"] = (f - proj["frame0"]) / proj["fps"] if proj.get("fps") else None
            for e, code in enumerate(codes):
                v = eval(code, ns)  # noqa: S307 - the caller's own expression
                expr_vals[e].append(np.array(v, float) if not isinstance(v, (int, float, bool)) else float(v))
        if want_cam:
            cam = sc.camera
            cam_names.append(cam.name if cam else None)
            if cam is not None:
                _camera_into(out, "cam", i, cam, dg, fish_errors)
            row = []
            for j, o in enumerate(outs):                # the output's own camera of the shot in the cut on this frame
                oc = bpy.data.objects.get((by_cam.get(cam.name) or {}).get(o) or "") if cam is not None else None
                oc = oc or cam
                row.append(oc.name if oc else None)
                if oc is not None:
                    _camera_into(out, "cam_out", (i, j), oc, dg, fish_errors)
            out_names.append(row)
    for e, vals in enumerate(expr_vals):
        out[f"expr_{e}"] = np.array(vals, float)
    skin_meta = [sk.save(out, k) for k, sk in enumerate(skins)]
    np.savez(args["out"], **out)
    uses = {}
    for n in args.get("props") or []:
        root = bpy.data.objects.get(n)
        if root is None or "mk_use" not in root.keys():
            raise ValueError(f"prop {n!r}: no prop root with stored use points (rebuild the scene)")
        uses[n] = json.loads(root["mk_use"])
    reply = {"out": args["out"], "frames": len(frames), "bones": meta_b, "objects": objects, "exprs": exprs,
             "colliders": resolved_specs, "meshes": meshes, "skins": skin_meta, "props": uses}
    if want_cam:
        cams = {n for n in cam_names if n} | {n for row in out_names for n in row if n}
        reply["camera"] = {"names": cam_names, "sensor_fit": {n: bpy.data.objects[n].data.sensor_fit for n in cams},
                           "resolution": [sc.render.resolution_x, sc.render.resolution_y],
                           "pixel_aspect": [sc.render.pixel_aspect_x, sc.render.pixel_aspect_y],
                           "fisheye_errors": fish_errors, "outputs": outs, "output_names": out_names}
    return reply


@op("visibility")
def visibility(args):
    """Ray tests from the active camera. args: frames, points (exprs giving a point or a list of points per frame),
    ignore (object names whose hits do not count: the subject's own meshes). Per frame: the share of points whose ray
    is blocked and by what; and whether the camera sits inside a closed mesh (rays in 6 directions all hit back
    faces)."""
    sc = bpy.context.scene
    ns = _namespace(args.get("armature"))
    codes = [compile(e, "<mk visibility>", "eval") for e in args.get("points", [])]
    ignore = set(args.get("ignore", []))
    for arm_name in args.get("ignore_models", []):
        arm = _arm(arm_name)
        ignore |= {o.name for o in S.model_meshes(arm)}
    from mathutils import Vector
    dirs = [Vector(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    rows = []
    for f in args["frames"]:
        sc.frame_set(int(f))
        dg = bpy.context.evaluated_depsgraph_get()
        cam = sc.camera
        c = cam.evaluated_get(dg).matrix_world.translation.copy()
        ns["frame"] = f
        pts = []
        for code in codes:
            v = eval(code, ns)  # noqa: S307
            arr = np.array(v, float).reshape(-1, 3)
            pts += [Vector(p) for p in arr]
        blocked, by = 0, {}
        for p in pts:
            d = p - c
            dist = d.length
            if dist < 1e-6:
                continue
            origin, left = c, dist
            while True:
                hit, loc, nrm, _i, ob, _m = sc.ray_cast(dg, origin, d.normalized(), distance=left)
                if not hit:
                    break
                name = ob.original.name if hasattr(ob, "original") else ob.name
                if name in ignore or ob.hide_render or not ob.visible_camera:
                    step = (loc - origin).length + 1e-4
                    origin, left = loc + d.normalized() * 1e-4, left - step
                    if left <= 0:
                        break
                    continue
                blocked += 1
                by[name] = by.get(name, 0) + 1
                break
        inside_by = None                                   # inside a closed mesh a render shows (not a glow volume,
        hits = []                                          # a hidden collider or an ignored object)
        for dvec in dirs:
            origin, first = c, (False, None, False)
            for _ in range(64):
                hit, loc, nrm, _i, ob, _m = sc.ray_cast(dg, origin, dvec)
                if not hit:
                    break
                name = ob.original.name if hasattr(ob, "original") else ob.name
                if name in ignore or ob.hide_render or not ob.visible_camera:
                    origin = loc + dvec * 1e-4
                    continue
                first = (True, name, nrm.dot(dvec) > 0)
                break
            hits.append(first)
        if all(h[0] and h[2] for h in hits) and len({h[1] for h in hits}) == 1:
            inside_by = hits[0][1]
        rows.append({"frame": f, "points": len(pts), "blocked": blocked, "by": by, "camera": cam.name,
                     "inside": inside_by})
    return rows
