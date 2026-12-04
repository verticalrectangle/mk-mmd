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
  `renamed` (the build's names made the part's own, `isolate`), the sizes of the dump (its times in `times.json`);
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


def used(objects, extra=()):
    """{kind: [datablocks]} the objects use: themselves, their data, shape keys, materials, the node groups their
    trees reach, the actions of all of those (an action, NLA strips' actions), and [(owner, animated datablock)] as
    scene_dump's `anim` takes them. `extra`: datablocks of a part beside its objects (a motion's actions, a material
    part's materials), with what they use likewise."""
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
    for idb in extra:
        add(NP.ID_KINDS.get(idb.id_type, idb.id_type.lower() + "s"), idb)
    for m in out["materials"]:
        if m.use_nodes and m.node_tree is not None:
            for g in _trees(m.node_tree, []):
                add("node_groups", g)
    for o in objects:                                  # a geometry-nodes modifier's group (and the groups it reaches)
        for md in o.modifiers:
            g = getattr(md, "node_group", None) if md.type == "NODES" else None
            if g is not None:
                add("node_groups", g)
                for sub in _trees(g, []):
                    add("node_groups", sub)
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


def fragment(objects, out, own_collections=(), extra=()):
    """Write the scene-file fragment of `objects` (bpy objects) and `extra` (other datablocks of the part: `used`) to
    the folder `out` (scene_dump's format; module docstring); `own_collections`: names of the collections made with
    the part. Returns the document."""
    os.makedirs(out, exist_ok=True)
    use, animated, users = used(objects, extra)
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
                         "collections": SD.bone_collections(a), **SD.custom(a)} for a in use["armatures"]]
    doc["meshes"] = [{"name": m.name, "shape_keys": SD.name(m.shape_keys), "vertices": len(m.vertices),
                      "materials": [SD.name(x) for x in m.materials], **SD.custom(m)} for m in use["meshes"]]
    doc["shape_keys"] = [SD.shape_keys(k) for k in use["shape_keys"]]
    doc["curves"] = [{"name": c.name, "type": c.bl_rna.identifier, "shape_keys": SD.name(c.shape_keys),
                      "materials": [SD.name(x) for x in c.materials],
                      "props": SD.generic(c, skip={"splines"}, depth=1), "splines": [SD.spline(s) for s in c.splines],
                      **SD.custom(c)} for c in use["curves"]]
    doc["cameras"] = [{"name": c.name, "props": SD.generic(c), **SD.custom(c)} for c in use["cameras"]]
    doc["lights"] = [{"name": c.name, "props": SD.generic(c, depth=1), **SD.custom(c)} for c in use["lights"]]
    doc["actions"] = [{"name": a.name, "id_root": a.id_root, "frame_range": [SD.num(x) for x in a.frame_range],
                       "use_frame_range": a.use_frame_range, "use_cyclic": a.use_cyclic,
                       "fcurves": [keys.fcurve(fc, users.get(a.name) or _owner(a)) for fc in a.fcurves]}
                      for a in use["actions"]]
    doc["anim"] = [SD.anim(owner, idb, keys) for owner, idb in animated]
    doc["materials"] = [{"name": m.name, "use_nodes": m.use_nodes, **SD.custom(m)} for m in use["materials"]]   # as scene_dump
    doc["node_groups"] = [g.name for g in use["node_groups"]]
    doc["collections"] = _collections(objects, set(own_collections), scene)
    doc["fcurves"] = keys.fcurves
    doc["arrays"] = keys.close()
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
    return doc


def _collections(objects, own, scene):
    """The collections the objects are in, each with only the part's objects (in the collection's own order: the
    order they were linked, which Blender keeps) and own children: an own collection whole (with its view layers'
    settings), a stage's one as where the part links into, and a stage's collection an own one is a child of."""
    every = [scene.collection, *bpy.data.collections]
    layer = SD.layer_collections(bpy.context.view_layer.layer_collection, {})
    out = {}

    def rec(c):
        if c.name not in out:
            out[c.name] = {"name": c.name, "own": c.name in own, "children": [], "objects": [],
                           "hide_render": c.hide_render, "hide_viewport": c.hide_viewport, "hide_select": c.hide_select,
                           "layer_collection": layer.get(c.name)}
        return out[c.name]

    names = {o.name for o in objects}
    for c in {c for o in objects for c in o.users_collection}:
        rec(c)["objects"] = [x.name for x in c.objects if x.name in names]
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


def lit(objects, out, materials=(), node_groups=()):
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
    - `_material_doc` of every material in its slots (and of `materials`, a part's own beside its objects), the node
      groups they reach and `node_groups` (a part's own: a geometry-nodes tree) with what those reach (`_interface`,
      `graph`, `_keyed`) and `_image` of every image they name (packed and generated ones written into
      `out`/images/)."""
    from .build import bake_lit as BL
    blob = BL._Blob(os.path.join(out, "lit.bin"))
    used_ = {"groups": set(), "images": set(), "objects": set()}
    recs, mats = [], [m.name for m in materials]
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
    objs = {}                                        # every object's slots, shadow flag and evaluated bounds
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objects:
        slots = [s.material.name if s.material else None for s in o.material_slots]
        mats += [m for m in slots if m is not None and m not in mats]          # a curve's, a text's too
        ev = o.evaluated_get(dg)
        objs[o.name] = {"type": o.type, "materials": slots, "shadow": bool(o.display.show_shadows),
                        "bound_box": [list(c) for c in ev.bound_box]}
    docs = {m: BL._material_doc(bpy.data.materials[m], used_) for m in mats}
    groups, todo = {}, sorted(used_["groups"] | {g.name for g in node_groups})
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
    from .runtime import CTX
    root = (CTX.get("project") or {}).get("root")
    for rec in images.values():                      # a file of the project: by its place in the project (another
        f = rec.get("file")                          # copy of it has the file there), else as it is (the assets')
        if root and f and os.path.isabs(f) and os.path.commonpath([os.path.abspath(root), f]) == os.path.abspath(root):
            rec["project_file"] = os.path.relpath(f, root)
    doc = {"file": "lit.bin", "meshes": recs, "objects": objs, "materials": docs, "groups": groups, "images": images,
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

def encode(value):
    """A maker's return value as JSON: a datablock as {"$id": [bpy.data collection, name]}, a tuple as {"$tuple":
    [...]}, lists and dicts kept, anything else as scene_dump's `plain` writes it (NP.decode reads it back)."""
    if isinstance(value, bpy.types.ID):
        return {"$id": [NP.ID_KINDS.get(value.id_type, value.id_type.lower() + "s"), value.name]}
    if isinstance(value, tuple):
        return {"$tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return SD.plain(value)


def _ids(value):
    if isinstance(value, bpy.types.ID):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _ids(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _ids(v)


def _maker(m, kind):
    """(module, top-level name) of a maker as `sc.part` names one: a callable, "package.module:function", or
    "library:<builder>" (the library's set or prop builder of that name)."""
    import importlib
    import sys
    if isinstance(m, str) and m.startswith("library:"):
        b = m.split(":", 1)[1]
        if kind == "set":
            from .library import sets as LIB
        else:
            from .library import props as LIB
        fn = LIB.load_all()[b]
    elif isinstance(m, str):
        mod, _, fn = m.partition(":")
        return importlib.import_module(mod), fn
    else:
        fn = m
    return sys.modules[fn.__module__], fn.__name__


# Kinds whose maker writes files, not objects: it is given the part's folder as its first argument and the part is
# those files and its return value (a LUT: its .bin and its record).
FILE_KINDS = {"lut"}


def make(out, kind, name, build, args=(), kw=None, table=None, files=(), palette=None, makers=(), extra=None):
    """Run a part's maker `build(*args, **kw)` (Blender's backend's `sc.part`) and write what it made as the part
    `name` of `kind` to `out`; returns what `build` returned. The part is every object new after it (the first
    object the maker returns is its root), with the collections new after it; its card the set's (the third value)
    or the prop's (the second), a model's report its fourth; its key of `table`, `files`, `palette` and `makers`
    (`_maker`'s forms; none: `build` itself); a model's or a PMX prop's materials made unique in a merge, a library
    part's shared by name. A kind of `FILE_KINDS` is called `build(out, *args, **kw)` and is the files it writes
    there with its return value; a maker that returns no object (a measure) is its return value alone: then part.json
    holds the key and `returns` (and `files`), no fragment, meshes or capture."""
    maker = build
    if isinstance(build, str):                          # "package.module:function", as the backends take it
        mod, fn = _maker(build, kind)
        build = getattr(mod, fn)
    k = key(kind, table or {}, [_maker(m, kind) for m in (makers or [maker])], files, palette)
    extra = {"table": table, "key_files": [str(f) for f in files], "key_palette": palette, **(extra or {})}
    file_kind = kind in FILE_KINDS
    if file_kind:
        os.makedirs(out, exist_ok=True)
        value = build(out, *args, **(kw or {}))
    else:
        before, sel0 = snapshot(), _selection()
        value = build(*args, **(kw or {}))
        if kind not in ("model", "cast"):              # a model keeps what its import stored (Blender's cast stage
            bpy.context.view_layer.update()            # evaluates nothing after it): no evaluation before the dump
    root = next((x for x in _ids(value) if isinstance(x, bpy.types.Object)), None)
    ids = [] if root is not None else list(dict.fromkeys(_ids(value)))
    if root is None and (file_kind or not ids):         # files, or a value alone (a measure): no scene in it
        os.makedirs(out, exist_ok=True)
        write_meta(out, {"format": FORMAT, "kind": kind, "name": name, "key": k[0], "code_reach": k[1],
                         "clock": clock(), "versions": versions(), "returns": encode(value),
                         "files": sorted(f for f in os.listdir(out) if f != "part.json"), **extra})
        return value
    if file_kind:
        raise ValueError(f"part {kind} {name!r}: a {kind} part makes files, not objects")
    if root is None:                                    # datablocks without objects (a motion's actions, materials)
        effects = _effects(before, sel0)
        meta = dump(out, kind, name, [], None, key=k, before=before, materials="unique", returns=value, extra=extra,
                    ids=list(dict.fromkeys(ids + orphans([], before))))
        if effects:
            acts = meta.get("renamed", {}).get("actions", {})
            for e in effects:
                if "anim" in e:
                    e["anim"]["action"] = acts.get(e["anim"]["action"], e["anim"]["action"])
            meta["effects"] = effects
            write_meta(out, meta)
        _extras(out, meta, value)
        return value
    _stable_binds()
    objects = [root] + sorted((o for o in bpy.data.objects if o.name not in before["objects"] and o != root),
                              key=lambda o: o.name)
    own = sorted(c.name for c in bpy.data.collections if c.name not in before["collections"])
    seq = value if isinstance(value, (tuple, list)) else (value,)
    card = seq[2] if kind == "set" and len(seq) > 2 else seq[1] if kind == "prop" and len(seq) > 1 else None
    report = seq[3] if kind in ("model", "cast") and len(seq) > 3 else None
    pmx = any(str(f).lower().endswith((".pmx", ".pmd")) for f in files)
    meta = dump(out, kind, name, objects, root, card=card, report=report, key=k, before=before, own_collections=own,
                materials="unique" if kind in ("model", "cast") or pmx else "by_name", returns=value, extra=extra,
                ids=orphans(objects, before))
    _extras(out, meta, value)
    return value


def orphans(objects, before):
    """The datablocks the maker made that none of `objects` uses (a builder's material no slot takes, a PMX prop's
    armature data whose object it removed): Blender's scene keeps them until a save, so the part holds them too, in
    the order Blender made them."""
    use, _, _ = used(objects)
    held = {(k, x.name) for k, xs in use.items() for x in xs}
    out = []
    for k in NP.LISTED[1:] + ("materials", "node_groups"):
        out += [x for x in getattr(bpy.data, k) if x.name not in before.get(k, ()) and (k, x.name) not in held]
    return sorted(out, key=lambda x: x.session_uid)


def _owner(action):
    """A datablock of the file an unassigned action's F-curves resolve on (a motion's actions, made for an armature
    a later stage assigns them to): the kinds of its values (scene_dump's `value_flags`) are read on it. None when
    none is found."""
    if not len(action.fcurves):
        return None
    path = action.fcurves[0].data_path
    coll = NP.ID_KINDS.get(action.id_root)
    for idb in getattr(bpy.data, coll, ()) if coll else ():
        try:
            idb.path_resolve(path)
        except ValueError:
            continue
        return idb
    return None


def _stable_binds():
    """mmd_tools names a material morph's binding nodes `mmd_bind<hash(an object)>`: an address, other each run. In
    the maker's file only (nothing calls mmd_tools on them after the part is made) they are renamed `mmd_bind.<i>`, in
    an order of the material and the node's place, so a part made twice is the same bytes (Blender follows a node's
    rename into its tree's drivers and F-curves)."""
    for m in sorted(bpy.data.materials, key=lambda m: m.name):
        nt = m.node_tree if m.use_nodes else None
        if nt is None:
            continue
        binds = sorted((n for n in nt.nodes if n.name.startswith("mmd_bind")),
                       key=lambda n: (round(n.location[0], 3), round(n.location[1], 3), n.label, n.name))
        for i, n in enumerate(binds):
            n.name = f"mmd_bind.tmp{i}"                    # two passes: a new name never meets an old one
        for i, n in enumerate(binds):
            n.name = f"mmd_bind.{i:03d}"


def _selection():
    """({names of the selected objects}, the active object's name) of the scene now."""
    act = bpy.context.view_layer.objects.active
    return {o.name for o in bpy.context.scene.objects if o.select_get()}, act.name if act else None


def _effects(before, sel0):
    """What a maker did to objects it did not make (another part's, made first as a dependency): an action it
    assigned (mmd_tools' VMD import keys the model's root with a `<motion>_display` action), the selection and the
    active object it changed. [{"owner": ["objects", name], "anim": {...}} | {"owner", "select": bool} |
    {"owner", "active": True}], names as the dependency's part has them."""
    out = []
    selected, active = _selection()
    for o in bpy.context.scene.objects:
        if o.name not in before["objects"]:
            continue
        ad = o.animation_data
        if ad is not None and ad.action is not None and ad.action.name not in before["actions"]:
            out.append({"owner": ["objects", o.name], "anim": {
                "action": ad.action.name, "action_extrapolation": ad.action_extrapolation,
                "action_blend_type": ad.action_blend_type, "action_influence": ad.action_influence,
                "use_nla": ad.use_nla}})
        if (o.name in selected) != (o.name in sel0[0]):
            out.append({"owner": ["objects", o.name], "select": o.name in selected})
    if active != sel0[1] and active in before["objects"]:
        out.append({"owner": ["objects", active], "active": True})
    return out


def _extras(out, meta, value):
    """The maker-side captures (`_states`, `_captures`, `_evaluated`) into part.json."""
    states, caps, ev = _states(out, value), _captures(out, value), _evaluated(out, meta)
    if states:
        meta["states"] = states
    if caps:
        meta["captures"] = caps
    if ev:
        meta["meshes_eval"] = ev
    lit_path = os.path.join(out, "lit.json")
    if os.path.exists(lit_path):                       # for the merge (parts._capture): the capture's images and the
        with open(lit_path) as fh:                     # filepath of each (absolute, as the capture's `file` of a FILE
            lit_doc = json.load(fh)                    # image), its materials' mmd_tools ids
        ims = [bpy.data.images[n] for n in sorted(lit_doc.get("images") or {})]
        meta["images"] = {im.name: os.path.normpath(bpy.path.abspath(im.filepath, library=im.library))
                          if im.filepath else "" for im in ims}
        meta["material_ids"] = NP.material_ids(lit_doc)
    write_meta(out, meta)


def _evaluated(out, meta):
    """Each of the part's mesh objects with a NODES modifier, its depsgraph-evaluated mesh as a mesh file
    (`meshes_eval/<i>/`, mesh.json marked `"evaluated": true`, `object` the part's name): the bake's walk takes it as
    the object's geometry (its base mesh can be empty, a text's). {object: folder}."""
    import json as _json
    back = {v: k for k, v in (meta.get("renamed") or {}).get("objects", {}).items()}
    dg = bpy.context.evaluated_depsgraph_get()
    res = {}
    for name in meta.get("objects") or []:
        o = bpy.data.objects.get(back.get(name, name))
        if o is None or o.type != "MESH" or not any(m.type == "NODES" for m in o.modifiers):
            continue
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        tmp = bpy.data.objects.new(f"{o.name}.evaluated", me)
        tmp.matrix_world = o.matrix_world
        rel = f"meshes_eval/{len(res):03d}"
        try:
            path = MD.dump(tmp, os.path.join(out, rel))
        finally:
            bpy.data.objects.remove(tmp)
            bpy.data.meshes.remove(me)
        with open(path) as fh:
            doc = _json.load(fh)
        doc["object"], doc["evaluated"] = name, True
        with open(path, "w") as fh:
            _json.dump(doc, fh, indent=1)
        res[name] = rel
    return res


def _specs(value, key):
    """The `{key: [...] | {...}}` entries a maker's value holds (anywhere in it)."""
    if isinstance(value, dict):
        if key in value:
            got = value[key]
            yield from (got if isinstance(got, list) else [value] if key == "mk_capture" else [got])
        for k, v in value.items():
            if k != key:
                yield from _specs(v, key)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _specs(v, key)


def _state_specs(value):
    return _specs(value, "mk_states")


def _captures(out, value):
    """Each `{"mk_capture": "module:function", "args": {...}}` of the maker's value: `function(folder, **args)` called
    after the part is dumped, `folder` = `captures/<i>/` of the part (the function writes its arrays there and puts
    back what it changes: a kinetic word's prototypes); part.json `captures`: [{"function", "args", "folder",
    "result"}] (`result` its return value, as `encode` writes it). The function belongs in the part's `makers` so its
    code is in the key."""
    import importlib
    res = []
    for i, spec in enumerate(_specs(value, "mk_capture")):
        mod, _, fn = spec["mk_capture"].partition(":")
        rel = f"captures/{i:03d}"
        os.makedirs(os.path.join(out, rel), exist_ok=True)
        got = getattr(importlib.import_module(mod), fn)(os.path.join(out, rel), **(spec.get("args") or {}))
        bpy.context.view_layer.update()
        res.append({"function": spec["mk_capture"], "args": spec.get("args") or {}, "folder": rel,
                    "result": encode(got)})
    return res


def _states(out, value):
    """Each state of an object whose geometry a node's value chooses, captured as its own mesh (a value text's
    strings, a reveal's prefixes). An entry of the maker's `{"mk_states": [...]}`:

        {"object": name, "node": [node group, node, "outputs" | "inputs", index or name], "values": {state: value}}

    per state: the socket set to its value (that node's own keys muted meanwhile), the object evaluated, its evaluated
    mesh written as a static mesh is (`meshes`' mesh file and `lit`'s capture) into `states/<entry>/<state's
    index>/`; then the socket, the keys and the file as they were. The part's scene is not changed (the fragment is
    written before). Returns part.json's `states`: [{"object", "node", "states": {state: folder}}]."""
    specs = list(_state_specs(value))
    res = []
    for i, spec in enumerate(specs):
        o = bpy.data.objects[spec["object"]]
        tree_name, node_name, side, idx = spec["node"]
        tree = bpy.data.node_groups[tree_name]
        sock = getattr(tree.nodes[node_name], side)[idx]
        prefix = f'nodes["{node_name}"].{side}[{idx if isinstance(idx, int) else repr(idx)}]'
        ad = tree.animation_data
        muted = [fc for fc in (ad.action.fcurves if ad is not None and ad.action is not None else ())
                 if fc.data_path.startswith(prefix) and not fc.mute]
        keep = sock.default_value
        for fc in muted:
            fc.mute = True
        rec = {"object": spec["object"], "node": list(spec["node"]), "states": {}}
        try:
            for j, (state, v) in enumerate(spec["values"].items()):
                sock.default_value = v
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True,
                                                     depsgraph=dg)
                tmp = bpy.data.objects.new(f"{o.name}.state", me)
                tmp.matrix_world = o.matrix_world
                bpy.context.scene.collection.objects.link(tmp)
                bpy.context.view_layer.update()
                rel = f"states/{i:03d}/{j:03d}"
                try:
                    MD.dump(tmp, os.path.join(out, rel))
                    lit([tmp], os.path.join(out, rel))
                finally:
                    bpy.data.objects.remove(tmp)
                    bpy.data.meshes.remove(me)
                rec["states"][str(state)] = rel
        finally:
            sock.default_value = keep
            for fc in muted:
                fc.mute = False
            bpy.context.view_layer.update()
        res.append(rec)
    return res


def dump(out, kind, name, objects, root, card=None, report=None, key=None, before=None, own_collections=(),
         materials="by_name", extra=None, capture=True, returns=None, ids=()):
    """Write the part `name` of `kind` ("set", "prop", "model"; "cast" the same as "model"): `objects` (bpy objects,
    its root among them), `root` (the object the stage places), `card` (a set's or prop's card), `report` (the stage's
    record), `key` (`key`'s answer: the key and the code it reached), `before` (`snapshot()` taken when the part
    began: the build's names it got only because of what came before it are made its own, `NP.isolate`),
    `own_collections` (made with it), `materials` ("by_name" or "unique": how a merge names its materials), `returns`
    (what the part's maker returned, kept as `encode` writes it: `NP.decode` gives it back), `ids` (datablocks of a
    part without objects: its actions, materials; `root` None). Returns part.json's document."""
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    objects = list(objects)
    if root is not None and root not in objects:
        objects.insert(0, root)
    meta = {"format": FORMAT, "kind": kind, "name": name, "key": key[0] if key else None,
            "code_reach": key[1] if key else None, "clock": clock(), "versions": versions(),
            "root": None if root is None else root.name,
            "root_world": None if root is None else [x for row in root.matrix_world for x in row],
            "objects": [o.name for o in objects], "card": card, "report": report, "materials": materials,
            "returns": None if returns is None else encode(returns), **(extra or {})}
    if kind == "prop":
        meta["measure"] = measure(root)
    t1 = time.perf_counter()
    doc = fragment(objects, os.path.join(out, "scene"), own_collections, ids)
    t2 = time.perf_counter()
    meta["meshes"] = meshes(objects, out)
    t3 = time.perf_counter()
    lit_doc = lit(objects, out, [x for x in ids if isinstance(x, bpy.types.Material)],
                  [x for x in ids if isinstance(x, bpy.types.NodeTree)]) if capture else None
    t4 = time.perf_counter()
    held = {k: [e["name"] for e in doc.get(k, [])] if k in NP.LISTED else
            [c["name"] for c in doc["collections"] if c["own"]] if k == "collections" else
            [e["name"] if isinstance(e, dict) else e for e in doc.get(k, [])] for k in KINDS}
    renamed = {}
    if before is not None:
        own = {k: [n for n in names if n not in before.get(k, set())] for k, names in held.items()}
        if materials == "by_name":
            own.pop("materials", None)
        for k in NP.SHARED:
            own.pop(k, None)
        renamed = NP.isolate(own, before)
    # the order Blender made them in (`session_uid`): a merge names them in it, as Blender named them in turn (a
    # model's key appended with its cached name `Key.004`, then the morph placeholder's new `Key`)
    meta["order"] = {k: [renamed.get(k, {}).get(n, n) for n in sorted(
        names, key=lambda n, k=k: getattr(getattr(bpy.data, k).get(n), "session_uid", 0))] for k, names in held.items()}
    if renamed:
        _rename_files(out, renamed, doc, meta, lit_doc)
    meta["renamed"] = renamed
    times = {"measure": round(t1 - t0, 3), "fragment": round(t2 - t1, 3), "meshes": round(t3 - t2, 3),
             "lit": round(t4 - t3, 3), "total": round(time.perf_counter() - t0, 3)}
    with open(os.path.join(out, "times.json"), "w") as fh:   # beside part.json: two makes of one part are the same bytes
        json.dump(times, fh)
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
    meta["returns"] = NP.rename_refs(meta.get("returns"), renamed)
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
    lit_doc["objects"] = {ob.get(k, k): dict(v, materials=[mt.get(x, x) for x in v["materials"]])
                          for k, v in lit_doc.get("objects", {}).items()}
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
    """The scene's clock the library's builders key their motion on (`mk_frame0`, the frame range, fps), and the frame
    the part was made on (`sc.part` is called on the build's current frame: what is evaluated, bounds, depends on it)."""
    sc = bpy.context.scene
    f0 = sc.get("mk_frame0")
    return {"frame_start": sc.frame_start, "frame_end": sc.frame_end, "fps": sc.render.fps,
            "fps_base": sc.render.fps_base, "frame0": None if f0 is None else float(f0), "frame": sc.frame_current}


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
