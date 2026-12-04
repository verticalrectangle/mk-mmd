"""sample: posed data over frames into one .npz, for checks and solvers (they never touch bpy); visibility: rays from
the camera. Both on the scene interface (mkmmd.scn): in Blender through `scn_bpy` as the ops always answered, natively
on a built scene file (`mk check` after a native build; mkmmd.native.checks), in one `sc.sample` of everything read.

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
everything.

How the values are read: bones, objects, cameras, the skins' evaluated vertices and the expressions in ONE
`sc.sample` over the frames (the expressions as columns where their form allows: mkmmd.blender.ops_core.Space); a
bone's world matrix is mathutils' `matrix_world @ pose_bone.matrix` (xf.matmul), the skins' and bounds' float64
arithmetic Blender's numpy's (mkmmd.core.exact); a camera's lens, sensor, shift and clip its data's F-curves
(`sc.curve`) or stored values; the active camera the timeline markers' (ops_core.active_cameras); the evaluated bounds
of geometry objects (`obj_bbox`) are read with the scene on each frame."""
import json
from fnmatch import fnmatchcase

import numpy as np

from .. import scn
from ..core import exact
from ..core import families as FAM
from ..core import fisheye as FE
from ..scn import xf
from . import scene as S
from .ops_core import Space, _blender, active_cameras
from .runtime import CTX, op
from .scene_shapes import GEOMETRY, render_meshes, resolve_collider


def _mat(m):
    return np.array([list(r) for r in m], float)


CAMERA = {"world": (4, 4), "lens": (), "sensor": (2,), "shift": (2,), "clip": (2,), "fisheye": (3,)}   # sampled per camera
FISHEYE_FIELDS = ("type", "panorama_type", "fisheye_lens", "fisheye_fov", "sensor_width", "sensor_height",
                  "sensor_fit", "shift_x", "shift_y") + tuple(f"fisheye_polynomial_k{i}" for i in range(5))
LENS = ("lens", "sensor_width", "sensor_height", "shift_x", "shift_y", "clip_start", "clip_end")   # may be keyed


class _Cameras:
    """The cameras' data on the frames: their world matrices (sampled), their lens fields (each an F-curve on the
    camera data evaluated on the frames, or its stored value), their fisheye parameters."""

    def __init__(self, sc, frames, names, got):
        self.sc, self.frames = sc, frames
        self.world = {n: got.matrix_world(n) for n in names}
        self.fields, self.fish, self.errors = {}, {}, {}
        for n in names:
            cd = sc.objects[n].data
            vals = {}
            for k in LENS:
                v = sc.curve(cd, k, 0, frames)
                vals[k] = (np.full(len(frames), float(getattr(cd, k))) if v is None else np.asarray(v, float))
                vals[k] = vals[k].astype(np.float32).astype(float)           # a camera's fields are 32-bit floats
            self.fields[n] = vals
            try:
                lens = FE.params({k: getattr(cd, k) for k in FISHEYE_FIELDS})
            except FE.FisheyeError as e:
                self.errors[n] = str(e)
                self.fish[n] = (-1.0, 0.0, 0.0)
                continue
            self.fish[n] = (0.0, 0.0, 0.0) if lens is None else (FE.CODES[lens[0]], lens[1], lens[2])

    def into(self, out, prefix, at, i, name):
        """Camera `name` on frame index i into the arrays <prefix>_world ... <prefix>_fisheye at index `at`."""
        cd = self.sc.objects[name].data
        f = self.fields[name]
        out[prefix + "_world"][at] = self.world[name][i]
        out[prefix + "_lens"][at] = f["lens"][i] if cd.type == "PERSP" else 0.0
        out[prefix + "_sensor"][at] = (f["sensor_width"][i], f["sensor_height"][i])
        out[prefix + "_shift"][at] = (f["shift_x"][i], f["shift_y"][i])
        out[prefix + "_clip"][at] = (f["clip_start"][i], f["clip_end"][i])
        if self.fish[name][0] != 0.0:
            out[prefix + "_fisheye"][at] = self.fish[name]


def _arm(name):
    return S.find_armature(name or None)


# ---------------------------------------------------------------- skinned meshes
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


def _heaviest(g, bones):
    """Each vertex's heaviest vertex group that is a bone of `bones` ([V] index into its groups, -1 none): the first
    of the largest positive weights in the vertex's own order, as a loop over `v.groups` keeps it."""
    start, grp, wt = g.deform
    V = len(start) - 1
    top = np.full(V, -1)
    names = list(g.group_names)
    if not len(grp) or not names:
        return top
    vid = np.repeat(np.arange(V), np.diff(start))
    isbone = np.array([n in bones for n in names] + [False])
    grp = np.asarray(grp, np.int64)
    ok = isbone[np.where((grp >= 0) & (grp < len(names)), grp, len(names))] & (wt > 0)
    sel = np.flatnonzero(ok)
    o = sel[np.lexsort((sel, -wt[sel].astype(float), vid[sel]))]
    first = o[np.r_[True, vid[o][1:] != vid[o][:-1]]] if len(o) else o
    top[vid[first]] = grp[first]
    return top


class _Skin:
    """One skin request (module docstring: skins). A mesh whose modifiers change its vertex count cannot be compared
    with its rest vertex by vertex: it is left out and named in `skipped`, as one a cloth or soft-body modifier moves
    is. `ask` adds its meshes to the sample's request, `fill` reads them from the sample."""

    def __init__(self, sc, spec):
        arm = self.arm = _arm(spec.get("armature"))
        self.regions = list(spec["regions"])
        self.region_bones = {r: _region_bones(arm, spec["regions"][r]) for r in self.regions}
        of = {b: k for k, r in enumerate(self.regions) for b in self.region_bones[r]}
        bones = set(arm.data.bones.keys())
        inv = exact.inv(_mat(sc.world(arm)))
        self.parts, self.objects, self.bones, self.skipped = [], [], [], {}
        index_of = {}
        rest, tris, region, top_bone, owner, off = [], [], [], [], [], 0
        for ob in S.model_meshes(arm):
            sim = [md.type for md in ob.modifiers if md.type in SIMULATED]
            if sim:
                self.skipped[ob.name] = f"a {sim[0].lower().replace('_', ' ')} modifier moves it"
                continue
            g = sc.geometry(ob, cache=True)
            n = len(g.vertices)
            n_eval = len(sc.mesh(ob).vertices)
            if n_eval != n:
                self.skipped[ob.name] = f"its modifiers make {n_eval} vertices of its {n}"
                continue
            groups = list(g.group_names)
            top = _heaviest(g, bones)                                  # the heaviest bone (not mmd_tools' own groups)
            reg = np.array([of.get(groups[k], -1) if k >= 0 else -1 for k in top], int)
            if not (reg >= 0).any():
                continue
            T = np.asarray(g.triangles, np.int32).reshape(-1, 3)
            T = T[(reg[T] >= 0).any(1)]
            used = np.unique(T)
            index = np.full(n, -1, np.int64)
            index[used] = np.arange(len(used)) + off
            M = exact.mm(inv, _mat(sc.world(ob)))
            co = np.asarray(g.vertices, np.float32)
            rest.append(exact.mm(co[used].astype(float), M[:3, :3].T) + M[:3, 3])
            tris.append(index[T])
            region.append(reg[used])
            for k in top[used]:
                if k >= 0 and groups[k] not in index_of:
                    index_of[groups[k]] = len(self.bones)
                    self.bones.append(groups[k])
            top_bone.append(np.array([index_of[groups[k]] if k >= 0 else -1 for k in top[used]], int))
            owner.append(np.full(len(used), len(self.objects), int))
            self.parts.append((ob, used, off))
            self.objects.append(ob.name)
            off += len(used)
        cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)            # noqa: E731
        self.rest, self.tris = cat(rest, (0, 3)), cat(tris, (0, 3))
        self.region, self.top, self.owner = cat(region, 0), cat(top_bone, 0), cat(owner, 0)
        self.n = off

    def ask(self, req):
        req.world(self.arm)
        for ob, _, _ in self.parts:
            req.world(ob).mesh(ob)

    def fill(self, got, F):
        """The posed vertices on every frame, in the armature's space."""
        self.posed = np.zeros((F, self.n, 3), np.float32)
        inv = exact.inv(got.matrix_world(self.arm).astype(float))
        for ob, used, off in self.parts:
            M = exact.mm(inv, got.matrix_world(ob).astype(float))
            co = got.mesh(ob)[:, used].astype(float)
            self.posed[:, off:off + len(used)] = exact.mm(co, np.swapaxes(M[:, :3, :3], 1, 2)) + M[:, None, :3, 3]

    def save(self, out, k):
        out[f"skin_r_{k}"] = self.rest.astype(np.float32)
        out[f"skin_v_{k}"] = self.posed
        out[f"skin_t_{k}"] = self.tris.astype(np.int32)
        out[f"skin_g_{k}"] = self.region.astype(np.int16)
        out[f"skin_b_{k}"] = self.top.astype(np.int32)
        out[f"skin_o_{k}"] = self.owner.astype(np.int16)
        return {"armature": self.arm.name, "regions": self.regions, "region_bones": self.region_bones,
                "objects": self.objects, "bones": self.bones, "skipped": self.skipped}


def _box(sc, ob):
    """An object's evaluated bound box corners (8, 3) where the scene stands."""
    if _blender(sc):
        import bpy
        return np.array([list(c) for c in ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).bound_box])
    return np.asarray(sc.bounds(ob), float)


@op("sample")
def sample(args, sc=None, project=None):
    sc = sc or scn.current()
    project = project if project is not None else (CTX["project"] or {})
    frames = [int(f) for f in args["frames"]]
    default_arm = args.get("armature")
    resolved_specs = [resolve_collider(spec, default_arm, sc) for spec in args.get("colliders", [])]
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
            objects += sorted(o.name for o in sc.objects if fnmatchcase(o.name, n))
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
                            "scale": list(sc.world(arm).to_scale())}
    exprs = args.get("exprs", [])
    F = len(frames)
    out = {"frames": np.array(frames)}
    meshes = render_meshes(args.get("meshes") or [], out, sc)
    skins = [_Skin(sc, spec) for spec in args.get("skins") or []]
    want_cam = bool(args.get("camera"))
    outs = [o["name"] for o in project.get("outputs") or []]
    by_cam = {c: e["cameras"] for e in S.shot_table(sc.scene) for c in e["cameras"].values()} if want_cam else {}
    active = active_cameras(sc, frames) if want_cam else []
    cam_names = [c.name if c is not None else None for c in active]
    out_names = []
    for cn in cam_names:                                # each output's own camera of the shot in the cut on the frame
        row = []
        for o in outs:
            oc = (by_cam.get(cn) or {}).get(o) if cn is not None else None
            row.append(oc if oc and oc in sc.objects else cn)
        out_names.append(row)
    cams = sorted({n for n in cam_names if n} | {n for row in out_names for n in row if n})
    req = scn.Request()
    for arm, names in arms:
        req.world(arm)
        if names:
            req.bones(arm, names, matrix=True)
    for n in objects:
        req.world(n)
    for n in cams:
        req.world(n)
    for sk in skins:
        sk.ask(req)
    space = Space(sc, frames, default_arm, project) if exprs else None
    for e in exprs:                                    # the expressions' reads ride on the same sample
        space.want(e)
    if space is not None:
        space.into(req)
    got = sc.sample(req, frames) if req else None
    if space is not None:                              # what the expressions asked is in `got`: no second walk
        space.take(got, req)
    for k, (arm, names) in enumerate(arms):
        A = got.matrix_world(arm)
        out[f"arm_world_{k}"] = A.astype(float)
        out[f"bone_rest_{k}"] = np.array([_mat(arm.data.bones[n].matrix_local) for n in names]).reshape(-1, 4, 4)
        out[f"bone_world_{k}"] = (xf.matmul(A[:, None], got.bones(arm).matrix[:, [got.bones(arm).index(n)
                                                                                   for n in names]]).astype(float)
                                  if names else np.zeros((F, 0, 4, 4)))
    out["obj_world"] = (np.stack([got.matrix_world(n).astype(float) for n in objects], 1) if objects
                        else np.zeros((F, 0, 4, 4)))
    out["obj_bbox"] = np.zeros((F, len(objects), 2, 3))      # world bounds of the evaluated geometry (0, 0: none)
    geo = [(j, sc.objects[n]) for j, n in enumerate(objects) if sc.objects[n].type in GEOMETRY]
    if geo:
        keep = sc.frame_current
        for i, f in enumerate(frames):                      # bounds where the scene stands: on each frame
            sc.goto(f)
            for j, ob in geo:
                corners = _box(sc, ob)
                if len(corners) and np.ptp(corners, axis=0).max() > 1e-9:
                    W = out["obj_world"][i, j]
                    w = exact.mm(corners, W[:3, :3].T) + W[:3, 3]
                    out["obj_bbox"][i, j] = (w.min(0), w.max(0))
        sc.goto(keep)
    for sk in skins:
        sk.fill(got, F)
    for e, expr in enumerate(exprs):
        out[f"expr_{e}"] = np.array([np.array(v, float) if not isinstance(v, (int, float, bool)) else float(v)
                                     for v in space.values(expr)], float)
    fish_errors = {}
    if want_cam:
        cd = _Cameras(sc, frames, cams, got)
        fish_errors = {n: cd.errors[n] for n in cams if n in cd.errors}
        for k, shape in CAMERA.items():
            out[f"cam_{k}"] = np.zeros((F,) + shape)
            if outs:
                out[f"cam_out_{k}"] = np.zeros((F, len(outs)) + shape)
        for i in range(F):
            if cam_names[i] is not None:
                cd.into(out, "cam", i, i, cam_names[i])
                for j, oc in enumerate(out_names[i]):
                    cd.into(out, "cam_out", (i, j), i, oc)
    skin_meta = [sk.save(out, k) for k, sk in enumerate(skins)]
    np.savez(args["out"], **out)
    uses = {}
    for n in args.get("props") or []:
        root = sc.objects.get(n)
        if root is None or "mk_use" not in root.keys():
            raise ValueError(f"prop {n!r}: no prop root with stored use points (rebuild the scene)")
        uses[n] = json.loads(root["mk_use"])
    reply = {"out": args["out"], "frames": len(frames), "bones": meta_b, "objects": objects, "exprs": exprs,
             "colliders": resolved_specs, "meshes": meshes, "skins": skin_meta, "props": uses}
    if want_cam:
        r = sc.scene.render
        reply["camera"] = {"names": cam_names, "sensor_fit": {n: sc.objects[n].data.sensor_fit for n in cams},
                           "resolution": [r.resolution_x, r.resolution_y],
                           "pixel_aspect": [r.pixel_aspect_x, r.pixel_aspect_y],
                           "fisheye_errors": fish_errors, "outputs": outs, "output_names": out_names}
    return reply


# ---------------------------------------------------------------- rays from the camera
DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
CHUNK = 32                     # frames whose evaluated meshes are held at once (natively)


@op("visibility")
def visibility(args, sc=None, project=None):
    """Ray tests from the active camera. args: frames, points (exprs giving a point or a list of points per frame),
    ignore (object names whose hits do not count: the subject's own meshes). Per frame: the share of points whose ray
    is blocked and by what; and whether the camera sits inside a closed mesh (rays in 6 directions all hit back
    faces). The points are evaluated over all the frames at once (ops_core.Space); the rays are Blender's
    `scene.ray_cast` in Blender, natively `mkr-rig`'s BVH over the evaluated world triangles of every geometry object
    a ray may stop at (`_NativeRays`)."""
    sc = sc or scn.current()
    frames = list(args["frames"])
    space = Space(sc, frames, args.get("armature"), project)
    pts = [[] for _ in frames]
    for e in args.get("points", []):
        for i, v in enumerate(space.values(e)):
            pts[i] += [tuple(p) for p in np.array(v, float).reshape(-1, 3)]
    ignore = set(args.get("ignore", []))
    for arm_name in args.get("ignore_models", []):
        ignore |= {o.name for o in S.model_meshes(_arm(arm_name))}
    if _blender(sc):
        return _blender_rays(frames, pts, ignore)
    return _NativeRays(sc, frames, ignore).rows(pts)


def _blender_rays(frames, pts, ignore):
    """The rays through Blender's `scene.ray_cast`, frame by frame (hits on ignored, render-hidden or camera-invisible
    objects passed through)."""
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene
    dirs = [Vector(d) for d in DIRS]
    rows = []
    for i, f in enumerate(frames):
        sc.frame_set(int(f))
        dg = bpy.context.evaluated_depsgraph_get()
        cam = sc.camera
        c = cam.evaluated_get(dg).matrix_world.translation.copy()
        blocked, by = 0, {}
        for p in pts[i]:
            d = Vector(p) - c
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
        rows.append({"frame": f, "points": len(pts[i]), "blocked": blocked, "by": by, "camera": cam.name,
                     "inside": inside_by})
    return rows


class _NativeRays:
    """The rays natively, against the evaluated world triangles of every geometry object a ray stops at (in the scene's
    view layer, not hidden from renders or the camera, not ignored: what Blender's walk passes through is left out),
    with `mkr-rig`'s BVH (`mkmmd.native.rig.Bvh`): the objects that stand still (world matrix the same on every frame,
    no modifier, no shape keys: their evaluated mesh is their mesh) in one world-space tree built once; a rigid object
    that moves (no modifier, no shape keys) in a tree of its own space built once, the rays carried into it; a deformed
    one (a modifier, shape keys: its mesh evaluated on each frame) in a tree of that frame's mesh, built only on the
    frames a ray crosses its world bounds. A ray's hit is the nearest over them. Normals stay outward through a mirroring
    world matrix (the inverse transpose), as Blender's do. An object whose evaluated mesh the native scene does not give
    (a curve's: no mesh dump; a mesh a stage changed whose hand-over the scene file lacks) cannot stop a ray: each row
    names them (`left_out`)."""

    def __init__(self, sc, frames, ignore):
        from ..native.model_rna import NotModelled
        from ..native.rig import RigError
        self.sc, self.frames = sc, frames
        obs = [o for o in sc.scene.objects if o.type in GEOMETRY and o.name not in ignore
               and not o.hide_render and o.visible_camera and not o.hide_viewport]
        self.tris, self.left_out, kept = {}, [], []
        for o in obs:
            try:
                self.tris[o.name] = np.asarray(sc.geometry(o, cache=True).triangles, np.int64).reshape(-1, 3)
            except NotModelled:
                self.left_out.append(o.name)
                continue
            kept.append(o)
        req = scn.Request()
        for o in kept:
            req.mesh(o)
        try:
            sc.sample(req, frames[:1])
        except RigError:                                 # find the meshes the evaluator refuses
            for o in list(kept):
                try:
                    sc.sample(scn.Request().mesh(o), frames[:1])
                except RigError:
                    kept.remove(o)
                    self.left_out.append(o.name)
        req = scn.Request()
        for o in kept:
            req.world(o)
        got = sc.sample(req, frames)
        self.W = {o.name: got.matrix_world(o) for o in kept}
        rigid = [o for o in kept if not len(o.modifiers) and o.data.shape_keys is None]   # its mesh is its mesh
        self.still = [o for o in rigid if (self.W[o.name] == self.W[o.name][:1]).all()]
        still = set(o.name for o in self.still)
        self.rigid = [o for o in rigid if o.name not in still]
        rigid = set(o.name for o in rigid)
        self.moving = [o for o in kept if o.name not in rigid]         # deformed: its mesh evaluated on each frame
        self.bvh0, self.own0, self.local = None, None, {}
        req = scn.Request()
        for o in self.still + self.rigid:
            req.mesh(o)
        m = sc.sample(req, frames[:1]) if req else None
        if self.still:
            self.bvh0, self.own0 = self._tree(self.still, [m.mesh(o)[0] for o in self.still],
                                              [self.W[o.name][0] for o in self.still])
        from ..native import rig
        for o in self.rigid:                              # a tree in the object's own space, the rays carried in
            v = m.mesh(o)[0].astype(float)
            if len(v) and len(self.tris[o.name]):
                self.local[o.name] = (rig.Bvh(v, None, self.tris[o.name]), v.min(0), v.max(0))

    def _tree(self, obs, verts, worlds):
        """A BVH over objects' world triangles, and each triangle's object (an index into `obs`)."""
        from ..native import rig
        V, T, own, base = [], [], [], 0
        for j, (o, v, W) in enumerate(zip(obs, verts, worlds)):
            t = self.tris[o.name]
            if np.linalg.det(W[:3, :3].astype(float)) < 0:
                t = t[:, ::-1]
            V.append(xf.matvec(W, v).astype(float))
            T.append(t + base)
            own.append(np.full(len(t), j))
            base += len(v)
        if not base or not sum(len(t) for t in T):
            return None, None
        return rig.Bvh(np.concatenate(V), None, np.concatenate(T)), np.concatenate(own)

    @staticmethod
    def _crossed(lo, hi, c, dirs, dist):
        """[objects] whose world box (lo, hi [M, 3]) one of the rays from `c` along `dirs` (unit) within `dist` crosses."""
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dirs                                                    # [R, 3]
            t1 = (lo[None] - c) * inv[:, None]
            t2 = (hi[None] - c) * inv[:, None]
        t1 = np.where(np.isnan(t1), -np.inf, t1)
        t2 = np.where(np.isnan(t2), np.inf, t2)
        near = np.minimum(t1, t2).max(2)
        far = np.maximum(t1, t2).min(2)
        return ((near <= far) & (far >= 0) & (near <= dist[:, None])).any(0)

    @staticmethod
    def _corners(box, W, corners):
        """The world places of a box's (lo, hi) eight corners carried by world matrix W."""
        W = np.asarray(W, float)
        return (box[0] + corners * (box[1] - box[0])) @ W[:3, :3].T + W[:3, 3]

    @staticmethod
    def _carried(bvh, W, c, dirs, lim):
        """Rays from world point `c` along `dirs` within `lim` cast in an object's space (its tree `bvh`, world matrix
        W): (world distance [R] (inf: no hit), world normal [R, 3] (outward also when W mirrors))."""
        W = np.asarray(W, float)
        Wi = np.linalg.inv(W)
        o = Wi[:3, :3] @ c + Wi[:3, 3]
        d = dirs @ Wi[:3, :3].T
        s = np.linalg.norm(d, axis=1)
        r = bvh.ray_cast_many(np.broadcast_to(o, (len(d), 3)).copy(), d / s[:, None], lim * s)
        got = r["index"] >= 0
        dist = np.where(got, r["distance"] / s, np.inf)
        n = np.where(got[:, None], r["normal"], 0.0) @ Wi[:3, :3]                 # the inverse transpose
        with np.errstate(divide="ignore", invalid="ignore"):
            n = n / np.linalg.norm(n, axis=1, keepdims=True)
        return dist, n

    def rows(self, pts):
        from ..native import rig
        sc = self.sc
        cams = active_cameras(sc, self.frames)
        names = sorted({c.name for c in cams if c is not None})
        req = scn.Request()
        for n in names:
            req.world(n)
        camw = sc.sample(req, self.frames)
        D = np.array(DIRS, float)
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
        rows = []
        for c0 in range(0, len(self.frames), CHUNK):
            fr = self.frames[c0:c0 + CHUNK]
            got, box = None, {}
            if self.moving:
                req = scn.Request()
                for o in self.moving:
                    req.mesh(o)
                got = sc.sample(req, fr)
                for o in self.moving:                       # object-space bounds on each frame of the chunk
                    m = got.mesh(o)
                    box[o.name] = (m.min(1), m.max(1)) if m.shape[1] else None
            for k, f in enumerate(fr):
                i = c0 + k
                cam = cams[i]
                c = camw.matrix_world(cam.name)[i][:3, 3].astype(float)
                P = np.asarray(pts[i], float).reshape(-1, 3)
                d = P - c
                dist = np.linalg.norm(d, axis=1)
                live = dist >= 1e-6
                dirs = np.concatenate([d[live] / dist[live, None], D])
                lim = np.concatenate([dist[live], np.full(6, np.inf)])
                R = len(dirs)
                name, nrm, best = [None] * R, np.zeros((R, 3)), np.full(R, np.inf)
                if self.bvh0 is not None:
                    r = self.bvh0.ray_cast_many(np.broadcast_to(c, (R, 3)).copy(), dirs, lim)
                    for m in np.flatnonzero(r["index"] >= 0):
                        best[m], name[m] = r["distance"][m], self.still[self.own0[r["index"][m]]].name
                        nrm[m] = r["normal"][m]
                obs = [o for o in self.moving if box[o.name] is not None]
                hit = []                                    # (object, its tree in its own space, world matrix)
                if obs:
                    lo, hi = [], []
                    for o in obs:                           # world bounds: the object-space box's corners carried
                        b = box[o.name][0][k].astype(float), box[o.name][1][k].astype(float)
                        w = self._corners(b, self.W[o.name][i], corners)
                        lo.append(w.min(0))
                        hi.append(w.max(0))
                    for j in np.flatnonzero(self._crossed(np.array(lo), np.array(hi), c, dirs, lim)):
                        o = obs[j]
                        hit.append((o, rig.Bvh(got.mesh(o)[k].astype(float), None, self.tris[o.name]),
                                    self.W[o.name][i]))
                if self.local:
                    rl = [o for o in self.rigid if o.name in self.local]
                    ws = [self._corners(self.local[o.name][1:], self.W[o.name][i], corners) for o in rl]
                    near = self._crossed(np.array([w.min(0) for w in ws]), np.array([w.max(0) for w in ws]), c,
                                         dirs, lim)
                    hit += [(rl[j], self.local[rl[j].name][0], self.W[rl[j].name][i]) for j in np.flatnonzero(near)]
                for o, bvh, W in hit:
                    dt, nt = self._carried(bvh, W, c, dirs, lim)
                    for m in np.flatnonzero(dt < best):
                        best[m], name[m], nrm[m] = dt[m], o.name, nt[m]
                n = int(live.sum())
                blocked, by = 0, {}
                for h in name[:n]:
                    if h is not None:
                        blocked += 1
                        by[h] = by.get(h, 0) + 1
                hits = [(h is not None, h, h is not None and float(nrm[n + m] @ D[m]) > 0)
                        for m, h in enumerate(name[n:])]
                inside_by = None
                if all(h[0] and h[2] for h in hits) and len({h[1] for h in hits}) == 1:
                    inside_by = hits[0][1]
                rows.append({"frame": f, "points": len(pts[i]), "blocked": blocked, "by": by,
                             "camera": cam.name, "inside": inside_by, "left_out": self.left_out})
        return rows
