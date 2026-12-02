"""partial: the bake of a build in which only one cast member's tables changed (docs/build_speed.md: One cast member
changed; docs/design.md: Building, The rules of dependence).

Every bake keeps a frames record in the project's cache (`save`): what its frame loop read of each object on every frame
(matrices, visibility, shape-key values, the attributes materials read off an object, the lit section's values, the
layers' points), its clip search on each camera's frame (the least depth and the object it is of) and where the search
saw each object (clip.Reach), with a fingerprint of everything each object's evaluation reads (`fingerprints`: its
transform, parent, constraints, modifiers and the files they read, keys, drivers, NLA strips, custom properties, its
data). A build that the stamp says changed one member's tables alone (`ctx.member`) builds every stage whole, then
bakes with only the objects `live` evaluated on the frames (`Plan`): the member's objects, every object whose
fingerprint is not the record's, and whatever hangs on one of them (parented to it, a constraint, modifier, driver or
curve aimed at it), followed through. The other objects' readings are the record's; the bake's arrays of bones come
from the last bake.bin, the frame-by-frame geometries from the last bake.bin and lit.bin; everything after the loop
(the capture, the glTF export, bake.bin and lit.bin, the self-check) runs as in a whole bake, on the whole scene, and
so do the frames the self-check and the bend fit read Blender's meshes on. A scene this cannot be sure of is baked
whole: an object whose evaluation reads what no pointer names (physics, geometry nodes, particles, instancing, a
driver on a data block of another kind), screen type, point rings, animated node trees, a record of another bake."""
import hashlib
import json
import os
import re
import shutil
import time

import bpy
import numpy as np

from ... import cache as CA
from ...core import buildstamp as BS
from .. import freeze as FRZ
from .. import scope as SCOPE
from . import bake_lit as BL
from . import clip as CLP

VERSION = 2                                # of the record and of what a fingerprint reads
FOLDER = "bake_frames"                     # in the project's cache: one record per saved scene
UNSURE = {"CLOTH", "SOFT_BODY", "COLLISION", "PARTICLE_SYSTEM", "DYNAMIC_PAINT", "FLUID", "OCEAN", "NODES",
          "SURFACE", "EXPLODE", "PARTICLE_INSTANCE"}   # modifiers that read more than their pointers name, or the past
SKIP = {"matrix", "matrix_basis", "matrix_channel", "matrix_world", "matrix_local", "matrix_parent_inverse"}
BIND = re.compile(r"mmd_bind-?\d+")


class Refused(RuntimeError):
    """The loop's readings could not all be had: the bake runs whole."""


def folder(ctx, out_dir):
    return os.path.join(ctx.cache, FOLDER, hashlib.sha256(os.path.abspath(out_dir).encode("utf-8")).hexdigest()[:16])


# ------------------------------------------------------------------------------------------------------ fingerprints
def _val(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (set, frozenset)):                  # an enum flag: in a fixed order
        return tuple(sorted(str(x) for x in v))
    if isinstance(v, bpy.types.ID):
        return ("ID", v.name)
    if hasattr(v, "to_dict"):
        return repr(v.to_dict())
    if hasattr(v, "to_list"):
        return repr(v.to_list())
    if hasattr(v, "__len__"):
        try:
            return tuple(_val(x) for x in v)
        except TypeError:
            pass
    return repr(v)


_KINDS = {}                                # RNA struct identifier -> [(property, is a pointer)] `_rna` reads


def _rna(s, skip=SKIP):
    """The settings of an RNA struct: its type and every property one can set (an ID pointer by its name)."""
    kind = s.bl_rna.identifier
    props = _KINDS.get(kind)
    if props is None:
        props = _KINDS[kind] = [(p.identifier, p.type == "POINTER") for p in s.bl_rna.properties
                                if p.identifier != "rna_type" and p.identifier not in skip and not p.is_readonly
                                and p.type != "COLLECTION"]
    out = [getattr(s, "type", None)]
    for k, ptr in props:
        try:
            v = getattr(s, k)
        except AttributeError:
            continue
        if ptr:
            out.append((k, v.name if isinstance(v, bpy.types.ID) else None))
        else:
            out.append((k, _val(v)))
    return out


def _props(idb):
    """Custom properties, mmd_tools' per-run names of its bind node groups (`mmd_bind<id>`) aside: two builds of the
    same model name them otherwise, and nothing evaluates differently for it."""
    return BIND.sub("mmd_bind", repr([(k, _val(idb[k])) for k in idb.keys()]))


_IPO = {}


def _ipo(name):
    """The value foreach_get gives for a keyframe interpolation."""
    if not _IPO:
        items = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items
        _IPO.update({i.identifier: i.value for i in items})
    return _IPO[name]


def _fcurve(h, fc):
    """An F-curve's keys as its evaluation reads them: times and values, interpolation, and the handles, easing, back,
    amplitude and period only where a key's interpolation uses them."""
    kp = fc.keyframe_points
    n = len(kp)
    h.update(repr((fc.data_path, fc.array_index, fc.extrapolation, fc.mute, n,
                   [_rna(m) for m in fc.modifiers])).encode())
    ipo, co = np.empty(n, np.int32), np.empty(2 * n, np.float32)
    kp.foreach_get("interpolation", ipo)
    kp.foreach_get("co", co)
    h.update(ipo.tobytes())
    h.update(co.tobytes())
    reads = []
    if (ipo == _ipo("BEZIER")).any():
        reads += [("handle_left", 2), ("handle_right", 2)]
    if (ipo > _ipo("BEZIER")).any():
        reads += [("easing", 0), ("back", 1), ("amplitude", 1), ("period", 1)]
    for a, comp in reads:
        buf = np.empty(n * max(comp, 1), np.int32 if comp == 0 else np.float32)
        kp.foreach_get(a, buf)
        h.update(buf.tobytes())


class _Prints:
    def __init__(self):
        self.actions = {}

    def action(self, act):
        if act is None:
            return None
        got = self.actions.get(act.name)
        if got is None:
            h = hashlib.sha1()
            for fc in act.fcurves:
                _fcurve(h, fc)
            got = self.actions[act.name] = h.hexdigest()
        return got

    def anim(self, h, idb):
        ad = getattr(idb, "animation_data", None) if idb is not None else None
        if ad is None:
            h.update(b"-")
            return
        h.update(repr((self.action(ad.action), ad.action_extrapolation, ad.action_blend_type, ad.action_influence,
                       ad.use_nla, ad.use_tweak_mode)).encode())
        for fc in ad.drivers:
            _fcurve(h, fc)
            d = fc.driver
            h.update(repr((d.type, d.expression, d.use_self,
                           [(v.name, v.type, [(t.id_type, t.id.name if t.id else None, t.data_path, t.bone_target,
                                               t.transform_type, t.transform_space, t.rotation_mode)
                                              for t in v.targets]) for v in d.variables])).encode())
        for tr in ad.nla_tracks:
            h.update(repr((tr.name, tr.mute, tr.is_solo)).encode())
            for s in tr.strips:
                h.update(repr((_rna(s), self.action(s.action))).encode())
                for fc in s.fcurves:
                    _fcurve(h, fc)


def _data(h, d, P):
    """What an object's data gives its evaluation."""
    h.update(repr((type(d).__name__, d.name, _props(d))).encode())
    P.anim(h, d)
    if isinstance(d, bpy.types.Mesh):
        nv, nl, npoly = len(d.vertices), len(d.loops), len(d.polygons)
        co, lv = np.empty(3 * nv, np.float32), np.empty(nl, np.int32)
        d.vertices.foreach_get("co", co)
        d.loops.foreach_get("vertex_index", lv)
        ls = np.empty(npoly, np.int32)
        d.polygons.foreach_get("loop_start", ls)
        h.update(repr((nv, nl, npoly, [m.name if m else None for m in d.materials])).encode())
        for a in (co, lv, ls):
            h.update(a.tobytes())
        sk = d.shape_keys
        if sk is not None:
            h.update(repr((sk.name, sk.use_relative, sk.reference_key.name)).encode())
            P.anim(h, sk)
            for kb in sk.key_blocks:
                h.update(repr((kb.name, kb.value, kb.mute, kb.relative_key.name, kb.slider_min, kb.slider_max,
                               kb.vertex_group, kb.interpolation)).encode())
                kb.data.foreach_get("co", co)
                h.update(co.tobytes())
    elif isinstance(d, bpy.types.Curve):
        h.update(repr(_rna(d)).encode())
        for s in d.splines:
            h.update(repr(_rna(s)).encode())
            for pts, attrs in ((s.points, (("co", 4), ("radius", 1), ("tilt", 1), ("weight", 1))),
                               (s.bezier_points, (("co", 3), ("handle_left", 3), ("handle_right", 3), ("radius", 1),
                                                  ("tilt", 1)))):
                for a, comp in attrs:
                    buf = np.empty(len(pts) * comp, np.float32)
                    pts.foreach_get(a, buf)
                    h.update(buf.tobytes())
    elif isinstance(d, bpy.types.Armature):
        for b in d.bones:
            h.update(repr((b.name, b.parent.name if b.parent else None, _val(b.matrix_local), tuple(b.head_local),
                           tuple(b.tail_local), b.use_connect, b.use_inherit_rotation, b.inherit_scale,
                           b.use_local_location, b.use_relative_parent, b.use_deform, b.bbone_segments)).encode())
    elif isinstance(d, (bpy.types.Camera, bpy.types.Light)):
        h.update(repr(_rna(d)).encode())
    else:
        h.update(repr(_rna(d)).encode())


def fingerprints(sc, names=None):
    """({object name: hex digest of what its evaluation reads}, {object name: the names it hangs on}, [what makes the
    scene one a partial bake cannot be sure of]) for every object of the scene (`names`: those objects only)."""
    P, prints, deps, unsure = _Prints(), {}, {}, []
    owners = {}
    for o in sc.objects:
        if o.data is not None:
            owners.setdefault((type(o.data).__name__, o.data.name), []).append(o.name)
            sk = getattr(o.data, "shape_keys", None)
            if sk is not None:
                owners.setdefault(("Key", sk.name), []).append(o.name)
    datas = {}
    for o in (sc.objects if names is None else [bpy.data.objects[k] for k in sorted(names) if k in bpy.data.objects]):
        h = hashlib.sha1()
        dep = set()
        if o.parent is not None:
            dep.add(o.parent.name)
        h.update(repr((o.type, o.data.name if o.data else None, o.parent.name if o.parent else None, o.parent_type,
                       o.parent_bone, tuple(o.parent_vertices), _val(o.matrix_parent_inverse), tuple(o.location),
                       o.rotation_mode, tuple(o.rotation_euler), tuple(o.rotation_quaternion),
                       tuple(o.rotation_axis_angle), tuple(o.scale), tuple(o.delta_location),
                       tuple(o.delta_rotation_euler), tuple(o.delta_rotation_quaternion), tuple(o.delta_scale),
                       o.hide_render, o.hide_viewport, o.instance_type, o.track_axis, o.up_axis, tuple(o.color),
                       o.pass_index, [s.material.name if s.material else None for s in o.material_slots],
                       [s.link for s in o.material_slots], _props(o))).encode())
        if o.instance_type != "NONE" or len(o.particle_systems):
            unsure.append(f"{o.name} instances geometry")
        owned = [o.constraints]
        if o.pose is not None:
            for pb in o.pose.bones:
                h.update(repr((pb.name, _rna(pb), _props(pb))).encode())
                owned.append(pb.constraints)
        for cons in owned:
            for c in cons:
                ts = SCOPE._pointers(c)
                dep.update(t.name for t in ts)
                h.update(repr((_rna(c), [t.name for t in ts])).encode())
        for m in o.modifiers:
            if m.type in UNSURE:
                unsure.append(f"{o.name}'s {m.type} modifier")
            ts = SCOPE._pointers(m)
            dep.update(t.name for t in ts)
            h.update(repr((_rna(m), [t.name for t in ts])).encode())
            if m.type == "MESH_CACHE":
                p = bpy.path.abspath(m.filepath)
                h.update(repr(CA.fingerprint(p) if os.path.isfile(p) else None).encode())
        P.anim(h, o)
        if o.data is not None:
            dep.update(t.name for t in SCOPE._pointers(o.data))
            key = (type(o.data).__name__, o.data.name)
            if key not in datas:
                hd = hashlib.sha1()
                _data(hd, o.data, P)
                datas[key] = hd.hexdigest()
            h.update(datas[key].encode())
        for idb in (o, o.data, getattr(o.data, "shape_keys", None)):
            ad = getattr(idb, "animation_data", None) if idb is not None else None
            for fc in (ad.drivers if ad is not None else ()):
                for v in fc.driver.variables:
                    for t in v.targets:
                        if t.id is None or isinstance(t.id, bpy.types.Scene):
                            continue
                        if isinstance(t.id, bpy.types.Object):
                            dep.add(t.id.name)
                        elif (type(t.id).__name__, t.id.name) in owners:
                            dep.update(owners[(type(t.id).__name__, t.id.name)])
                        else:
                            unsure.append(f"a driver of {o.name} reads {t.id_type} {t.id.name}")
        prints[o.name] = h.hexdigest()
        dep.discard(o.name)
        deps[o.name] = dep
    for coll in (bpy.data.materials, bpy.data.worlds, bpy.data.node_groups):
        for idb in coll:
            ad = idb.animation_data
            if ad is not None and (ad.action is not None or len(ad.drivers) or len(ad.nla_tracks)):
                unsure.append(f"{type(idb).__name__} {idb.name} is animated")
    if sc.rigidbody_world is not None:
        unsure.append("a rigid body world")
    return prints, deps, unsure


# ---------------------------------------------------------------------------------------------------- the record
def _files(out_dir):
    return {f: BS.file_stamp(os.path.join(out_dir, f)) for f in ("bake.json", "bake.bin", "lit.bin")}


def save(ctx, out_dir, prints, st, t0):
    """Keep the frames record of the bake just written at `out_dir` (module docstring); `st`: what bake.bake read."""
    lit, n = st["lit"], st["n"]
    arrays, meta = {}, {}

    def put(key, a):
        arrays[f"a{len(arrays)}"] = np.ascontiguousarray(a)
        meta[key] = f"a{len(arrays) - 1}"
    for i, o in enumerate(st["meshes"]):
        put(f"N/{o.name}", st["node_arr"][i].astype(np.float32))
        put(f"S/{o.name}", st["shown_arr"][i])
    for i, name in enumerate(st["vis_names"]):
        put(f"V/{name}", st["vis_arr"][i])
    for name, a in st["morphs"].items():
        put(f"K/{name}", a)
    for i, (holder, prop) in enumerate(st["tints"]):
        put(f"T/{holder}|{prop}", st["tint_vals"][i])
    for i, name in enumerate(lit.watch):
        put(f"LS/{name}", lit.shown_arr[i])
    for t in lit.tracks:
        put(f"LM/{t.ob.name}", t.M.astype(np.float32))
        put(f"LT/{t.ob.name}", t.shown)
        if t.keys is not None:
            put(f"LK/{t.ob.name}", t.keys)
    for h in lit.tracks + lit.flex:
        if h.oattr is not None:
            put(f"LA/{h.ob.name}", h.oattr.vals)
    for o, rows in lit.lights:
        put(f"LL/{o.name}", rows)
    for name, M in st["node_objects"].items():
        put(f"LO/{name}", M)
    for fx in lit.flex:
        put(f"LF/{fx.ob.name}", fx.M)
        put(f"LFf/{fx.ob.name}", fx.frames)
    for key, p in lit.points.items():
        put(f"P/{key}", p["xyz"])
    doc = {"version": VERSION, "frame0": ctx.frame0, "n": n, "files": _files(out_dir), "prints": prints[0],
           "arrays": meta, "flex": {fx.ob.name: fx.why for fx in st["flex"]},
           "lit_flex": {fx.ob.name: fx.why for fx in lit.flex},
           "points": {key: p["errors"] for key, p in lit.points.items()},
           "clip": st["clip"].seen if st["clip"] is not None else None}
    dest = folder(ctx, out_dir)
    tmp = dest + f".{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    np.savez(os.path.join(tmp, "arrays.npz"), **arrays)
    if st["clip"] is not None:
        st["clip"].reach.save(os.path.join(tmp, "reach.npz"))
    with open(os.path.join(tmp, "record.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    return round(time.time() - t0, 2)


# ---------------------------------------------------------------------------------------------------------- the plan
class Plan:
    """What a partial bake evaluates (`live`, `scope`) and how it fills in the rest (`fill`)."""

    def __init__(self, ctx, out_dir, rec, live, scope, z, why):
        self.ctx, self.out_dir, self.rec, self.live, self.scope, self.z, self.why = ctx, out_dir, rec, live, scope, z, why
        self.kept = rec["clip"]

    def array(self, key):
        name = self.rec["arrays"].get(key)
        if name is None:
            raise Refused(f"the record has no {key}")
        return self.z[name]

    def fill(self, st):
        """The readings of the objects that were not live, from the record and the last bake."""
        n, lit, live = st["n"], st["lit"], self.live
        for i, o in enumerate(st["meshes"]):
            if o.name not in live:
                st["node_arr"][i] = self.array(f"N/{o.name}")
                st["shown_arr"][i] = self.array(f"S/{o.name}")
        for i, name in enumerate(st["vis_names"]):
            if name not in live:
                st["vis_arr"][i] = self.array(f"V/{name}")
        for name, a in st["morphs"].items():
            if name not in live:
                a[:] = self.array(f"K/{name}")
        for i, (holder, prop) in enumerate(st["tints"]):
            if holder not in live:
                st["tint_vals"][i] = self.array(f"T/{holder}|{prop}")
        for i, name in enumerate(lit.watch):
            if name not in live:
                lit.shown_arr[i] = self.array(f"LS/{name}")
        for t in lit.tracks:
            if t.ob.name not in live:
                t.M[:] = self.array(f"LM/{t.ob.name}")
                t.shown[:] = self.array(f"LT/{t.ob.name}")
                if t.keys is not None:
                    t.keys[:] = self.array(f"LK/{t.ob.name}")
        for h in lit.tracks + lit.flex:
            if h.oattr is not None and h.ob.name not in live:
                h.oattr.vals[:] = self.array(f"LA/{h.ob.name}")
        for o, rows in lit.lights:
            if o.name not in live:
                rows[:] = self.array(f"LL/{o.name}")
        for name, M in lit.node_objects.items():
            if name not in live:
                M[:] = self.array(f"LO/{name}")
        for key, p in lit.points.items():
            if not p.get("live"):
                p["xyz"][:] = self.array(f"P/{key}")
                p["errors"] = {e: list(fs) for e, fs in self.rec["points"][key].items()}
        old = self.old_bake()
        self._joints(st, old)
        self._flex(st, old)
        self._lit_flex(lit, old)
        used = {o.find_armature().name for i, o in enumerate(st["meshes"])
                if st["shown_arr"][i].any() and o.find_armature() is not None} | set(lit.armatures())
        missing = sorted(a for a in used if a not in live and a not in self.old_arms)
        if missing:
            raise Refused(f"the last bake has no joints of {missing}")

    def old_bake(self):
        with open(os.path.join(self.out_dir, "bake.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        flt = np.memmap(os.path.join(self.out_dir, "bake.bin"), "<f4", "r")
        lit = np.memmap(os.path.join(self.out_dir, "lit.bin"), np.uint8, "r")
        return doc, flt, lit

    def _joints(self, st, old):
        doc, flt, _ = old
        n = st["n"]
        recs = {a["name"]: a for a in doc["armatures"]}
        self.old_arms = set(recs)
        for name, J in st["joints"].items():
            if name in self.live or name not in recs:
                continue
            r = recs[name]
            if r["bones"] != st["bone_names"][name]:
                raise Refused(f"{name}'s bones are not the last bake's")
            size = n * len(r["bones"]) * 12
            J[:] = np.asarray(flt[r["offset"]:r["offset"] + size]).reshape(J.shape)

    def _flex(self, st, old):
        doc, flt, _ = old
        recs = {e["name"]: e for e in doc["by_frame"]}
        whys = self.rec["flex"]
        for fx in st["flex"]:
            name = fx.ob.name
            if name in self.live:
                continue
            if name not in whys:
                raise Refused(f"the record has no {name}")
            fx.why, fx.verts, fx.tris, fx.geoms, fx.size = whys[name], [], [], [], 0
            fx.frames = [-1] * st["n"]
            e = recs.get(name)
            if e is None:
                continue
            if whys[name] is not None:
                raise Refused(f"{name} is in the last bake and not baked by its record")
            tri_at = {}
            for vat, nv, tat, nt in e["geoms"]:
                fx.verts.append(np.array(flt[vat:vat + 6 * nv]).reshape(-1, 6))
                if tat not in tri_at:
                    tri_at[tat] = len(fx.tris)
                    fx.tris.append(np.array(flt[tat:tat + 4 * nt]).reshape(-1, 4))
                    fx.size += 4 * nt
                fx.size += 6 * nv
                fx.geoms.append([len(fx.verts) - 1, nv, tri_at[tat], nt])
            fx.frames = list(e["frames"])

    def _lit_flex(self, lit, old):
        doc, _, blob = old
        recs = {m["name"]: m for m in doc["lit"]["meshes"] if m["kind"] == "by_frame" and m["instance"] is None}
        whys = self.rec["lit_flex"]
        for fx in lit.flex:
            name = fx.ob.name
            if name in self.live:
                continue
            if name not in whys:
                raise Refused(f"the record has no lit {name}")
            fx.why = whys[name]
            fx.M[:] = self.array(f"LF/{name}")
            fx.frames[:] = self.array(f"LFf/{name}")
            fx.geoms, fx.last, fx.blob = [], None, None
            e = recs.get(name)
            if e is None:
                continue
            geoms = json.loads(json.dumps(e["by_frame"]["geoms"]))
            spans = []
            for g in geoms:
                spans.append((g["triangles"]["offset"], 12 * g["triangles"]["count"]))
                for spec in g["attributes"].values():
                    spans.append((spec["offset"], 4 * spec["comp"] * g["vertices"]))
            base, end = min(s for s, _ in spans), max(s + k for s, k in spans)
            for g in geoms:
                g["triangles"]["offset"] -= base
                for spec in g["attributes"].values():
                    spec["offset"] -= base
            with open(fx.path, "wb") as fh:
                fh.write(np.asarray(blob[base:end]).tobytes())
            b = BL._Blob.__new__(BL._Blob)
            b.path, b.fh, b.size = fx.path, open(fx.path, "ab"), end - base
            fx.blob, fx.geoms = b, geoms
            fx.mats = list(e["materials"])

    def walk_rest(self, sc, wins, lit, clip):
        """On the whole scene: the frames the self-check and the bend fit read Blender's meshes on, and the clip
        search's frames the partial one left (Clip.redo), in frame order."""
        truth = {lit.frame0 + k for k in lit.check_k + lit.fit_k}
        redo = set(clip.redo) if clip is not None else set()
        for f in sorted(truth | redo):
            FRZ.frame_set(sc, f, wins)
            if f in truth:
                lit._truth(f - lit.frame0, bpy.context.evaluated_depsgraph_get())
            if f in redo:
                clip.frame(f)
        return len(truth), len(redo)


def plan(ctx, sc, out_dir, got, lit, clip, st):
    """The Plan of a partial bake when `ctx.member` names the member whose tables alone changed and the record and the
    scene allow one; else None (with the reason logged): the bake runs whole. `got`: fingerprints()."""
    member = getattr(ctx, "member", None)
    if not member:
        return None
    prints, deps, unsure = got

    def no(why):
        ctx.log(f"bake: whole, not for {member} alone: {why}")
        return None
    path = folder(ctx, out_dir)
    try:
        with open(os.path.join(path, "record.json"), encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return no("no frames record of the last bake")
    if rec.get("version") != VERSION or rec.get("n") != st["n"] or rec.get("frame0") != ctx.frame0:
        return no("the record is of another clip")
    if rec.get("files") != _files(out_dir):
        return no("the bake beside the scene is not the one the record was made with")
    if unsure:
        return no("; ".join(unsure[:3]))
    if lit.screen or lit.instancers or st["point_rings"]:
        return no("screen type, instances or point rings")
    if clip is None and ctx.clip is not None:
        return no("the clip search ran on the scene before the loop")
    m = ctx.cast.get(member)
    if m is None or m.root is None:
        return no(f"no cast member {member!r} in the scene")
    seeds = {m.root.name} | {o.name for o in m.root.children_recursive}
    seeds |= {o.name for o in [m.arm, *m.meshes] if o is not None}
    for v in (m.ik or {}).values():
        for o in (v if isinstance(v, (tuple, list)) else [v]):
            if isinstance(o, bpy.types.Object):
                seeds.add(o.name)
    old = rec["prints"]
    changed = {k for k, v in prints.items() if old.get(k) != v}
    users = {}
    for k, ds in deps.items():
        for d in ds:
            users.setdefault(d, set()).add(k)
    live, todo = set(), list(seeds | changed)
    while todo:
        k = todo.pop()
        if k in live:
            continue
        live.add(k)
        todo.extend(users.get(k, ()))
    if 5 * len(live) > 4 * len(prints):            # the walk would cost what a whole one does, and the clip twice
        return no(f"{len(live)} of {len(prints)} objects are live")
    for key, p in lit.points.items():
        names = BS.named_objects(p["expr"])
        if names is None:
            return no(f"layer point {key} reads the scene otherwise than by object names")
        p["live"] = bool(names & live) or any(k not in old for k in names)
        p["names"] = names
    scope = set(live) | set(st["cams"])
    for c in st["cams"]:                           # what a camera's depth of field focuses on: read with its rows
        fo = getattr(getattr(bpy.data.objects[c].data, "dof", None), "focus_object", None)
        if fo is not None:
            scope.add(fo.name)
    for p in lit.points.values():
        if p["live"]:
            scope |= p["names"]
    todo = list(scope)
    while todo:                                    # with what they hang on (scope.only follows the rest)
        k = todo.pop()
        for d in deps.get(k, ()):
            if d not in scope:
                scope.add(d)
                todo.append(d)
    try:
        z = np.load(os.path.join(path, "arrays.npz"), allow_pickle=False)
    except (OSError, ValueError):
        return no("the record's arrays cannot be read")
    if clip is not None:
        reach = CLP.Reach.kept(os.path.join(path, "reach.npz"), live)
        if reach is None or rec.get("clip") is None:
            return no("the record has no clip search")
        clip.reach = ctx.clip_reach = reach
    objs = [bpy.data.objects[k] for k in sorted(scope) if k in bpy.data.objects]
    ctx.log(f"bake: for {member} alone: {len(live)} objects live ({len(changed)} changed, {len(seeds)} hers), "
            f"{len(objs)} evaluated; changed: {sorted(changed - seeds)[:60]}")
    return Plan(ctx, out_dir, rec, live, objs, z, {"member": member, "live": len(live), "changed": len(changed),
                                                   "evaluated": len(objs)})
