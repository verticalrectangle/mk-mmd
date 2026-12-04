"""A part from inside Blender: a set, a prop or a cast model as a stage made it, written to a folder a later build loads
instead of running Blender (~/mk-scratch/native/specs/parts.md; the native side, the merge, is mkmmd/native/parts.py).

    k = part_dump.key(kind, table, [(builder_module, "builder_name"), ...], files, palette)
    part_dump.dump(OUT, kind, name, objects, root, card=..., report=..., key=k, before=snapshot())

OUT gets:

- `part.json`: kind ("set", "prop", "cast"), name, `key` and `code_reach` (the definitions `mkmmd.cache.reach` found
  from its makers: the native side hashes them again from the source, `parts.fresh`), `clock` and `versions` (in
  the key), `root` and `root_world` (its world matrix when dumped: the merge moves the part by the stage's placement
  against it), `objects`, `card` (a set's or prop's card as the stage holds it), `measure` (what placement reads
  that Blender computes: `place.local_bounds`, `local_layers`), `report` (the stage's record of it), `materials`
  ("by_name": a library builder's, shared by name in a merge; "unique": a model's), `meshes` {object: folder},
  `renamed` (the build's names made the part's own, `isolate`), the times and sizes of the dump;
- `scene/`: a scene-file fragment (`fragment`): the format of mkmmd/blender/scene_dump.py, of the given objects only,
  with the armatures, meshes, curves, cameras, lights and shape keys they use, the actions and drivers of all of those
  and of their materials and node groups, and the collections they are in (`own`: made with the part, else a stage's
  collection the part's objects are linked into);
- `meshes/<i>/`: each mesh object's geometry (mkmmd/blender/mesh_dump.py, the mesh file);
- `lit.json`, `lit.bin`, `images/`: the bake's static capture of the part (`lit`), made by bake_lit's own functions.
"""

import json
import os
import time

import bpy
import numpy as np

from ..native import parts as NP
from . import mesh_dump as MD
from . import scene_dump as SD

FORMAT = NP.FORMAT

# The bpy.data collections a part's datablocks are named in (mkmmd.native.parts.NAMED).
KINDS = NP.NAMED
DATA_KINDS = NP.DATA_KINDS


def snapshot():
    """{kind: set of names} of the file's datablocks now: what a part made is what is new after it."""
    return {k: {x.name for x in getattr(bpy.data, k)} for k in KINDS}


def _trees(nt, out):
    """Node groups reached from node tree `nt` (followed through), into the list `out`."""
    for n in nt.nodes:
        g = getattr(n, "node_tree", None) if n.type == "GROUP" else None
        if g is not None and g not in out:
            out.append(g)
            _trees(g, out)
    return out


def used(objects):
    """{kind: [datablocks]} the objects use: themselves, their data, shape keys, materials, the node groups their
    trees reach, the actions of all of those (an action, NLA strips' actions), and [(owner, animated datablock)] as
    scene_dump's `anim` takes them."""
    out = {k: [] for k in KINDS}
    seen = set()

    def add(kind, idb):
        if idb is not None and (kind, idb.name) not in seen:
            seen.add((kind, idb.name))
            out[kind].append(idb)

    for o in objects:
        add("objects", o)
        kind = DATA_KINDS.get(o.type)
        if kind is not None:
            add(kind, o.data)
            add("shape_keys", getattr(o.data, "shape_keys", None))
        for s in o.material_slots:
            add("materials", s.material)
    for m in out["materials"]:
        if m.use_nodes and m.node_tree is not None:
            for g in _trees(m.node_tree, []):
                add("node_groups", g)
    animated = []
    for kind in ("objects", "meshes", "armatures", "curves", "cameras", "lights", "shape_keys", "materials", "node_groups"):
        for idb in out[kind]:
            if getattr(idb, "animation_data", None) is not None:
                animated.append(({"collection": kind, "name": idb.name, "embedded": None}, idb))
            nt = getattr(idb, "node_tree", None) if kind in ("materials", "lights") else None
            if nt is not None and nt.animation_data is not None:
                animated.append(({"collection": kind, "name": idb.name, "embedded": "node_tree"}, nt))

    def strips(ss):
        for s in ss:
            add("actions", s.action)
            strips(s.strips)

    users = {}
    for _, idb in animated:
        ad = idb.animation_data
        if ad.action is not None:
            add("actions", ad.action)
            users.setdefault(ad.action.name, idb)
        for t in ad.nla_tracks:
            strips(t.strips)
            for s in t.strips:
                if s.action is not None:
                    users.setdefault(s.action.name, idb)
    return out, animated, users


def fragment(objects, out, own_collections=()):
    """Write the scene-file fragment of `objects` (bpy objects) to the folder `out` (scene_dump's format; module
    docstring); `own_collections`: names of the collections made with the part. Returns the document."""
    os.makedirs(out, exist_ok=True)
    use, animated, users = used(objects)
    scene = bpy.context.scene
    in_scene = {o.name for o in scene.objects}
    keys = SD.Keys(out)
    doc = {
        "format": SD.FORMAT,
        "fragment": True,
        "blender": bpy.app.version_string,
        "file": bpy.data.filepath,
        "enums": {
            "interpolation": SD.enum_codes(bpy.types.Keyframe, "interpolation"),
            "easing": SD.enum_codes(bpy.types.Keyframe, "easing"),
            "handle_type": SD.enum_codes(bpy.types.Keyframe, "handle_left_type"),
        },
    }
    doc["objects"] = [SD.obj(o, in_scene) for o in use["objects"]]
    doc["armatures"] = [{"name": a.name, "pose_position": a.pose_position, "bones": [SD.bone(b) for b in a.bones],
                         **SD.custom(a)} for a in use["armatures"]]
    doc["meshes"] = [{"name": m.name, "shape_keys": SD.name(m.shape_keys), "vertices": len(m.vertices), **SD.custom(m)}
                     for m in use["meshes"]]
    doc["shape_keys"] = [SD.shape_keys(k) for k in use["shape_keys"]]
    doc["curves"] = [{"name": c.name, "type": c.bl_rna.identifier, "shape_keys": SD.name(c.shape_keys),
                      "props": SD.generic(c, skip={"splines"}, depth=1), "splines": [SD.spline(s) for s in c.splines],
                      **SD.custom(c)} for c in use["curves"]]
    doc["cameras"] = [{"name": c.name, "props": SD.generic(c), **SD.custom(c)} for c in use["cameras"]]
    doc["lights"] = [{"name": c.name, "props": SD.generic(c, depth=1), **SD.custom(c)} for c in use["lights"]]
    doc["actions"] = [{"name": a.name, "id_root": a.id_root, "frame_range": [SD.num(x) for x in a.frame_range],
                       "use_frame_range": a.use_frame_range, "use_cyclic": a.use_cyclic,
                       "fcurves": [keys.fcurve(fc, users.get(a.name)) for fc in a.fcurves]} for a in use["actions"]]
    doc["anim"] = [SD.anim(owner, idb, keys) for owner, idb in animated]
    doc["materials"] = [m.name for m in use["materials"]]
    doc["node_groups"] = [g.name for g in use["node_groups"]]
    doc["collections"] = _collections(objects, set(own_collections), scene)
    doc["fcurves"] = keys.fcurves
    doc["arrays"] = keys.close()
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
    return doc


def _collections(objects, own, scene):
    """The collections the objects are in, each with only the part's objects and own children: an own collection
    whole (with its view layers' settings), a stage's one as where the part links into, and a stage's collection an own
    one is a child of."""
    every = [scene.collection, *bpy.data.collections]
    layer = SD.layer_collections(bpy.context.view_layer.layer_collection, {})
    out = {}

    def rec(c):
        if c.name not in out:
            out[c.name] = {"name": c.name, "own": c.name in own, "children": [], "objects": [],
                           "hide_render": c.hide_render, "hide_viewport": c.hide_viewport, "hide_select": c.hide_select,
                           "layer_collection": layer.get(c.name)}
        return out[c.name]

    for o in objects:
        for c in o.users_collection:
            rec(c)["objects"].append(o.name)
    for c in every:
        for ch in c.children:
            if ch.name in own:
                rec(c)["children"].append(ch.name)
                rec(ch)
    return [out[k] for k in sorted(out)]


def meshes(objects, out):
    """Each mesh object's geometry (mesh_dump) under `out`/meshes/<i>: {object name: folder relative to `out`}."""
    res = {}
    for i, o in enumerate(o for o in objects if o.type == "MESH"):
        rel = f"meshes/{i:03d}"
        MD.dump(o, os.path.join(out, rel))
        res[o.name] = rel
    return res


def lit(objects, out):
    """The bake's static capture of the part (specs/bake.md (a)), written by bake_lit's own functions into
    `out`/lit.bin, `out`/images/ and returned as lit.json's document:

    - per mesh object, `_kind` (static, skinned, by_frame: a by-frame mesh is captured on every frame by the bake, here
      only its kind and why); `_reads` of its materials' trees; `_geom(me, reads, slots, base=reference key,
      fans=...)` as `_capture_track` calls it on the export frame (a mesh that bends, skinned or shape-keyed, split by
      Blender's corner fans, `_fans`: its topology's), written by `_write_geom`; a skinned mesh's `_skin` (joints,
      weights as `finish` writes them); `_morphs` of every relative key that can move it (the bake keeps those its
      clip moves: a choice of rows, per build); `src`, `corner`, `tri_loops` (Blender's vertex of each baked vertex,
      each corner's baked vertex, each triangle's corners) and a bending mesh's fans (`bend_static`: the fan of each
      corner, how many, smooth edges, each corner's next and previous corner, its edge): what the per-build bend fit
      (`Lit._fit`, on the clip's frames) lays its tables out by;
    - `_material_doc` of every material in its slots, the node groups they reach (`_interface`, `graph`, `_keyed`) and
      `_image` of every image they name (packed and generated ones written into `out`/images/)."""
    from .build import bake_lit as BL
    blob = BL._Blob(os.path.join(out, "lit.bin"))
    used_ = {"groups": set(), "images": set(), "objects": set()}
    recs, mats = [], []
    for o in objects:
        if o.type != "MESH":
            continue
        kind, arm, why = BL._kind(o)
        slots = [s.material.name if s.material else None for s in o.material_slots] or [None]
        mats += [m for m in slots if m is not None and m not in mats]
        rec = {"name": o.name, "kind": kind, "why": why, "materials": slots, "visible": BL._visible(o),
               "aspect": o.get("mk_aspect"), "object": BL._object_rec(o), "armature": arm.name if arm else None,
               "geom": None}
        recs.append(rec)
        if kind == "by_frame":
            continue
        me = o.data
        trees = [s.material.node_tree for s in o.material_slots if s.material and s.material.use_nodes]
        rec["object_reads"] = BL._object_reads(trees)
        reads = BL._reads(trees)
        sk = me.shape_keys
        nv, nl = len(me.vertices), len(me.loops)
        base = BL._get(sk.reference_key.data, "co", nv, 3) if sk is not None else None
        fans = None
        if (kind == "skinned" or sk is not None) and nl:      # it bends (bake_lit._Track.bends)
            cv = BL._get(me.loops, "vertex_index", nl, 1, np.int32)
            tot = BL._get(me.polygons, "loop_total", len(me.polygons), 1, np.int32)
            fans = BL._fans(me, cv, np.repeat(np.arange(len(tot), dtype=np.int32), tot))
        g = BL._geom(me, reads, len(o.material_slots), base=base, fans=None if fans is None else fans[0])
        if g is None:
            continue
        attrs, tris = BL._write_geom(blob, g)
        geom = {"vertices": int(len(g["src"])), "attributes": attrs, "triangles": tris, "slots": g["slots"],
                "corners": int(len(g["corner"])), "src": blob.put(g["src"], "u32"),
                "corner": blob.put(g["corner"], "u32"),
                "tri_loops": blob.put(g["tri_loops"], "u32"), "morphs": None, "bend_static": None}
        if fans is not None:
            fan, nfan, smooth_e, cnext, cprev, ce = fans
            geom["bend_static"] = {"fans": int(nfan), "edges": int(len(smooth_e)), "fan": blob.put(fan, "u32"),
                                   "smooth_edge": blob.put(np.asarray(smooth_e, np.uint32), "u32"),
                                   "next": blob.put(cnext, "u32"), "prev": blob.put(cprev, "u32"),
                                   "edge": blob.put(ce, "u32")}
        pairs = []

        def pairs_of(me=me):
            if not pairs:
                pairs.append(BL._pairs(me))
            return pairs[0]
        if kind == "skinned":
            skin, why = BL._skin(o, me, arm, pairs_of())
            if skin is None:
                rec["why"] = why
            else:
                J, W = skin[0][g["src"]], skin[1][g["src"]]
                for i, (jk, wk) in enumerate((("joints", "weights"), ("joints2", "weights2"))[:J.shape[1] // 4]):
                    attrs[jk] = {"offset": blob.put(J[:, 4 * i:4 * i + 4], "u16"), "comp": 4, "type": "u16"}
                    attrs[wk] = {"offset": blob.put(W[:, 4 * i:4 * i + 4], "f32"), "comp": 4, "type": "f32"}
        if sk is not None:
            idx, d = BL._morphs(o, me, pairs_of)
            if idx:
                geom["morphs"] = {"names": [sk.key_blocks[i].name for i in idx], "index": idx,
                                  "deltas": blob.put((d[:, g["src"]] @ BL.AXES3.T).astype(np.float32), "f32"),
                                  "count": len(idx)}
        rec["geom"] = geom
    blob.close()
    docs = {m: BL._material_doc(bpy.data.materials[m], used_) for m in mats}
    groups, todo = {}, sorted(used_["groups"])
    while todo:
        name = todo.pop()
        if name in groups:
            continue
        ng = bpy.data.node_groups[name]
        before = set(used_["groups"])
        groups[name] = {"interface": BL._interface(ng), "tree": BL.graph(ng, used_), "anim": [],
                        "keyed": BL._keyed("group", ng, ng)}
        todo.extend(sorted(used_["groups"] - before - set(groups)))
    images = {name: BL._image(bpy.data.images[name], out, i) for i, name in enumerate(sorted(used_["images"]))}
    doc = {"file": "lit.bin", "meshes": recs, "materials": docs, "groups": groups, "images": images,
           "node_objects": sorted(used_["objects"])}
    with open(os.path.join(out, "lit.json"), "w") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    return doc


def measure(root):
    """What placement reads of a part that Blender computes (build/place.py): `local_bounds` and `local_layers` of
    the visible geometry under `root`, in its frame."""
    from .build import place as PLACE
    lo, hi = PLACE.local_bounds(root)
    return {"local_bounds": [list(lo), list(hi)], "local_layers": [list(x) for x in PLACE.local_layers(root)]}


def _size(folder):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(folder) for f in fs)


def dump(out, kind, name, objects, root, card=None, report=None, key=None, before=None, own_collections=(),
         materials="by_name", extra=None, capture=True):
    """Write the part `name` of `kind` ("set", "prop", "cast"): `objects` (bpy objects, its root among them), `root`
    (the object the stage places), `card` (a set's or prop's card), `report` (the stage's record), `key` (`key`'s
    answer: the key and the code it reached), `before` (`snapshot()` taken when the part began: the build's names it
    got only because of what came before it are made its own, `NP.isolate`), `own_collections` (made with it),
    `materials` ("by_name" or "unique": how a merge names its materials). Returns part.json's document."""
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    objects = list(objects)
    if root not in objects:
        objects.insert(0, root)
    meta = {"format": FORMAT, "kind": kind, "name": name, "key": key[0] if key else None,
            "code_reach": key[1] if key else None, "clock": clock(), "versions": versions(), "root": root.name,
            "root_world": [x for row in root.matrix_world for x in row], "objects": [o.name for o in objects],
            "card": card, "report": report, "materials": materials, **(extra or {})}
    if kind == "prop":
        meta["measure"] = measure(root)
    t1 = time.perf_counter()
    doc = fragment(objects, os.path.join(out, "scene"), own_collections)
    t2 = time.perf_counter()
    meta["meshes"] = meshes(objects, out)
    t3 = time.perf_counter()
    lit_doc = lit(objects, out) if capture else None
    t4 = time.perf_counter()
    renamed = {}
    if before is not None:
        own = {}
        for k in KINDS:
            names = [e["name"] for e in doc.get(k, [])] if k in NP.LISTED else \
                [c["name"] for c in doc["collections"] if c["own"]] if k == "collections" else doc.get(k, [])
            own[k] = [n for n in names if n not in before.get(k, set())]
        if materials == "by_name":
            own.pop("materials", None)
        for k in NP.SHARED:
            own.pop(k, None)
        renamed = NP.isolate(own, before)
    if renamed:
        _rename_files(out, renamed, doc, meta, lit_doc)
    meta["renamed"] = renamed
    meta["times"] = {"measure": round(t1 - t0, 3), "fragment": round(t2 - t1, 3), "meshes": round(t3 - t2, 3),
                     "lit": round(t4 - t3, 3), "total": round(time.perf_counter() - t0, 3)}
    meta["sizes"] = {"scene": _size(os.path.join(out, "scene")), "meshes": _size(os.path.join(out, "meshes")),
                     "lit": sum(os.path.getsize(os.path.join(out, f)) for f in ("lit.bin", "lit.json")
                                if os.path.exists(os.path.join(out, f))),
                     "images": _size(os.path.join(out, "images"))}
    write_meta(out, meta)
    return meta


def write_meta(out, meta):
    with open(os.path.join(out, "part.json"), "w") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)


def _rename_files(out, renamed, doc, meta, lit_doc):
    """Give the part's files its own names (`renamed` {kind: {build name: part name}}): the fragment (NP.rename), the
    meshes' files' object, mesh and material names, the capture's meshes and materials, part.json's lists."""
    NP.rename(doc, renamed)
    with open(os.path.join(out, "scene", "scene.json"), "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
    ob, ms, mt = renamed.get("objects", {}), renamed.get("meshes", {}), renamed.get("materials", {})
    meta["root"] = ob.get(meta["root"], meta["root"])
    meta["objects"] = [ob.get(n, n) for n in meta["objects"]]
    meta["meshes"] = {ob.get(k, k): v for k, v in meta.get("meshes", {}).items()}
    for rel in meta["meshes"].values():
        p = os.path.join(out, rel, "mesh.json")
        with open(p) as fh:
            m = json.load(fh)
        m["object"], m["mesh"] = ob.get(m["object"], m["object"]), ms.get(m["mesh"], m["mesh"])
        m["materials"] = [mt.get(x, x) for x in m["materials"]]
        with open(p, "w") as fh:
            json.dump(m, fh, indent=1)
    if lit_doc is not None:
        rename_lit(out, lit_doc, renamed)


def rename_lit(out, lit_doc, renamed):
    """The capture's object and material names made the part's (`renamed`), lit.json written again."""
    ob, mt = renamed.get("objects", {}), renamed.get("materials", {})
    for r in lit_doc["meshes"]:
        r["name"] = ob.get(r["name"], r["name"])
        r["materials"] = [mt.get(x, x) for x in r["materials"]]
        r["armature"] = ob.get(r["armature"], r["armature"])
    lit_doc["materials"] = {mt.get(k, k): v for k, v in lit_doc["materials"].items()}
    lit_doc["node_objects"] = [ob.get(n, n) for n in lit_doc["node_objects"]]
    with open(os.path.join(out, "lit.json"), "w") as fh:
        json.dump(lit_doc, fh, ensure_ascii=False)


def mmd_tools_version():
    """The version of mmd_tools Blender runs (its manifest's contents' hash, as the cast import's key takes it)."""
    import sys
    from .. import cache as CA
    mod = next((m for n, m in sys.modules.items() if n.split(".")[-1] == "mmd_tools" and getattr(m, "__file__", None)),
               None)
    if mod is None:
        return None
    manifest = os.path.join(os.path.dirname(mod.__file__), "blender_manifest.toml")
    return CA.fingerprint(manifest) if os.path.exists(manifest) else str(getattr(mod, "bl_info", {}).get("version"))


def versions():
    """What of Blender's side a part's key takes: Blender's and mmd_tools' versions."""
    return {"blender": bpy.app.version_string, "mmd_tools": mmd_tools_version()}


def clock():
    """The scene's clock the library's builders key their motion on (`mk_frame0`, the frame range, fps)."""
    sc = bpy.context.scene
    f0 = sc.get("mk_frame0")
    return {"frame_start": sc.frame_start, "frame_end": sc.frame_end, "fps": sc.render.fps,
            "fps_base": sc.render.fps_base, "frame0": None if f0 is None else float(f0)}


def key(kind, table, makers, files=(), palette=None):
    """A part's key (mkmmd.native.parts.key) and the code it reached: `makers` [(module, top-level names...)], the
    functions that make the part (a builder; the stage's own making of it), followed through by mkmmd.cache.reach, with
    this module's `dump`; their union is what part.json keeps as `code_reach` and `code_of` fingerprints again from the
    source files."""
    import sys
    from .. import cache as CA
    groups = list(makers) + [(sys.modules[__name__], "dump")]
    reached = sorted({(m, n) for mod, *names in groups for m, n, _ in CA.reach(mod, *names)},
                     key=lambda p: (p[0], p[1] or ""))
    reached = [list(p) for p in reached]
    return NP.key(kind, table, NP.code_of(reached), files, palette, clock(), versions()), reached
