"""Parts: a set, a prop or a cast model as Blender made it, kept, and merged into one scene without Blender.

A part is a folder `mkmmd/blender/part_dump.py` writes from inside Blender (the layout and who reads what:
`~/mk-scratch/native/specs/parts.md`):

    part.json        kind, name, key, root and its world matrix when dumped, objects, the card, the stage's report,
                     what of the bake's static capture it holds, the naming policy of its materials
    scene/           a scene-file fragment (docs/native_build.md, "The scene file") of the part's objects only, with
                     the data, shape keys, actions and drivers they use, and the collections they are in
    meshes/<i>/      each mesh object's geometry (mkmmd/blender/mesh_dump.py)
    lit.json, lit.bin, images/   the bake's static capture of its meshes and materials (bake_lit's functions)

This module reads parts and merges them into a scene at the level of the scene file's JSON and its key arrays
(`merge`), as Blender's append would: a name the scene already has takes the lowest free `.NNN` of its base (what
Blender 4.2 gives a new or appended datablock, measured: `x`, `x.001`, `x.003` taken, a new `x` is `x.002`); node
groups are shared by name (the cast stage's append and the library's builders reuse them); a part made by a library
builder shares its materials and images by name too (its builder takes `bpy.data.materials.get(name)` before making
one), a model's materials are made unique and its images follow the cast stage's append (`_image_names`). The placement
the stage gives the part's root moves the part's objects with it.

`key` and `fresh` tell whether a part is what Blender would make now (its table, files, palette, the scene's clock,
the versions, and the code Blender reached when it made it, hashed again from the source: `code_of`); `compare` and
`summary` set two scene files side by side record by record.

No Blender here: plain Python and numpy (it also imports inside Blender, whose dump renames and keys with it).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

FORMAT = 1

# A scene file's datablock kinds by `id_type` (an `{"id_type", "name"}` reference) and an object's data by its type.
ID_KINDS = {
    "OBJECT": "objects",
    "MESH": "meshes",
    "ARMATURE": "armatures",
    "CURVE": "curves",
    "CAMERA": "cameras",
    "LIGHT": "lights",
    "KEY": "shape_keys",
    "ACTION": "actions",
    "COLLECTION": "collections",
    "MATERIAL": "materials",
    "NODETREE": "node_groups",
    "IMAGE": "images",
}
DATA_KINDS = {
    "MESH": "meshes",
    "ARMATURE": "armatures",
    "CURVE": "curves",
    "SURFACE": "curves",
    "FONT": "curves",
    "CAMERA": "cameras",
    "LIGHT": "lights",
}
# The fragment's lists of datablocks, in the order a merge names them.
LISTED = ("objects", "armatures", "meshes", "shape_keys", "curves", "cameras", "lights", "actions")
NAMED = LISTED + ("collections", "materials", "node_groups", "images")
# Shared by name whatever the part: an append remaps a node group or an image the scene has (cast._append), the
# library's builders take theirs by name.
SHARED = {"node_groups", "images"}
ARRAYS = ("key_frame", "key_value", "key_interp", "key_ext_f32", "key_ext_u8")
_SUFFIX = re.compile(r"^(.*)\.(\d{3,})$")
_APPENDED = re.compile(r"(.*)\.\d{3}")                  # cast._append's test of an appended copy's name


# ------------------------------------------------------------------------------------------------- the scene file
class Scene:
    """A scene file in memory: `doc` (scene.json) and its key arrays, each a list of chunks (numpy arrays; a file
    read is memory-mapped, merged chunks are joined only when written or asked for)."""

    def __init__(self, doc, arrays=None):
        self.doc = doc
        self.arrays = arrays if arrays is not None else {k: [] for k in ARRAYS}
        self._taken = None

    @classmethod
    def read(cls, folder):
        folder = Path(folder)
        with open(folder / "scene.json", encoding="utf-8") as fh:
            doc = json.load(fh)
        arrays = {}
        for k in ARRAYS:
            spec = doc["arrays"][k]
            shape = tuple(spec["shape"])
            if 0 in shape:
                arrays[k] = [np.zeros(shape, spec["dtype"])]
            else:
                arrays[k] = [np.memmap(folder / spec["file"], dtype=spec["dtype"], mode="r", shape=shape)]
        return cls(doc, arrays)

    def count(self, k):
        return sum(len(a) for a in self.arrays[k])

    def array(self, k):
        """The whole array `k` (joined once)."""
        parts = self.arrays[k]
        if len(parts) != 1:
            parts[:] = [np.concatenate(parts) if parts else np.zeros((0,) + _COLS.get(k, ()), _DTYPES[k])]
        return parts[0]

    def taken(self):
        """{kind: set of names} the scene holds (kept up to date by `merge`)."""
        if self._taken is None:
            d = self.doc
            self._taken = {k: {e["name"] for e in d.get(k, [])} for k in LISTED}
            self._taken["collections"] = {c["name"] for c in d.get("collections", [])}
            for k in ("materials", "node_groups", "images"):
                self._taken[k] = {_name(x) for x in d.get(k, [])}
            for a in d.get("anim", []):
                kind = a["owner"]["collection"]
                if kind in ("materials", "node_groups"):
                    self._taken[kind].add(a["owner"]["name"])
        return self._taken

    def write(self, out):
        """Write the scene file to the folder `out`; returns scene.json's path."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        doc = dict(self.doc)
        arrays = {}
        for k in ARRAYS:
            a = self.array(k)
            spec = dict(self.doc["arrays"][k]) if k in self.doc.get("arrays", {}) else {"file": _FILES[k], "dtype": _DTYPES[k]}
            spec["shape"] = list(a.shape)
            with open(out / spec["file"], "wb") as fh:
                fh.write(np.ascontiguousarray(a).tobytes())
            arrays[k] = spec
        doc["arrays"] = arrays
        path = out / "scene.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False, allow_nan=False)
        return path


_FILES = {"key_frame": "key_frame.f32", "key_value": "key_value.f32", "key_interp": "key_interp.u8",
          "key_ext_f32": "key_ext.f32", "key_ext_u8": "key_ext.u8"}
_DTYPES = {"key_frame": "float32", "key_value": "float32", "key_interp": "uint8", "key_ext_f32": "float32",
           "key_ext_u8": "uint8"}
_COLS = {"key_ext_f32": (7,), "key_ext_u8": (3,)}


def empty(scene=None):
    """An empty scene file (a base to merge parts into): the scene record `scene`, a scene collection, one view layer."""
    doc = {"format": 1, "blender": None, "file": None, "enums": {}, "scene": scene or {},
           "collections": [{"name": "Scene Collection", "children": [], "objects": [], "hide_render": False,
                            "hide_viewport": False, "hide_select": False}],
           "view_layers": [{"name": "ViewLayer", "use": True, "layer_collections": {
               "Scene Collection": {"exclude": False, "hide_viewport": False, "holdout": False, "indirect_only": False}}}],
           "objects": [], "armatures": [], "meshes": [], "shape_keys": [], "curves": [], "cameras": [], "lights": [],
           "actions": [], "anim": [], "fcurves": [], "arrays": {}}
    return Scene(doc, {k: [np.zeros((0,) + _COLS.get(k, ()), _DTYPES[k])] for k in ARRAYS})


# ------------------------------------------------------------------------------------------------- a part
class Part:
    """A part's folder: `meta` (part.json) and its fragment (`scene`, a Scene)."""

    def __init__(self, folder, meta, scene):
        self.folder, self.meta, self.scene = Path(folder), meta, scene

    @classmethod
    def read(cls, folder):
        folder = Path(folder)
        with open(folder / "part.json", encoding="utf-8") as fh:
            meta = json.load(fh)
        return cls(folder, meta, Scene.read(folder / "scene"))

    def names(self):
        """{kind: [names]} of the datablocks the part holds, in the order a merge names them."""
        d = self.scene.doc
        out = {k: [e["name"] for e in d.get(k, [])] for k in LISTED}
        out["collections"] = [c["name"] for c in d.get("collections", []) if c.get("own")]
        out["materials"] = [_name(x) for x in d.get("materials", [])]
        out["node_groups"] = list(d.get("node_groups", []))
        out["images"] = list(d.get("images", []))
        order = self.meta.get("order") or {}            # the order Blender made them in (part_dump: session_uid)
        return {k: ([n for n in order[k] if n in set(v)] + sorted(set(v) - set(order[k]), key=_order)
                    if k in order else sorted(v, key=_order)) for k, v in out.items()}


def _capture(part):
    """({image name: Blender's filepath}, {material name: mmd_tools' `material_id`, those >= 0}) of a part's capture,
    the images in the order a merge names them: part.json's `images` and `material_ids` when the maker recorded them,
    else lit.json's (a FILE image's path; any other none: never shared)."""
    imgs, ids = part.meta.get("images"), part.meta.get("material_ids")
    if isinstance(imgs, dict) and ids is not None:
        return imgs, ids
    p = part.folder / "lit.json"
    if not p.exists():
        return {}, {}
    with open(p, encoding="utf-8") as fh:
        lit = json.load(fh)
    recs = lit.get("images") or {}
    return ({n: recs[n]["file"] if recs[n].get("source") == "FILE" else None for n in sorted(recs)},
            material_ids(lit))


def material_ids(lit):
    """{material: mmd_tools' `material_id`} of a capture's (lit.json's) materials with one (>= 0)."""
    out = {}
    for k, v in (lit.get("materials") or {}).items():
        i = ((v.get("settings") or {}).get("mmd_material") or {}).get("material_id", -1)
        if i >= 0:
            out[k] = i
    return out


def _material_ids(ids, kind, mapping, scene_ids):
    """{scene name: material_id} of a part's materials (`ids` {part name: id}) merged into a scene whose materials'
    ids are `scene_ids`. A model's are renumbered after the scene's highest in their own order, as the cast stage's
    append does (`cast._append`, mmd_tools' own import the same); any other part's stay."""
    mt = mapping.get("materials", {})
    named = {mt.get(n, n): i for n, i in ids.items()}
    if kind != "model":
        return named
    top = max(scene_ids.values(), default=-1)
    return {n: top + 1 + j for j, n in enumerate(sorted(named, key=lambda n: (named[n], n)))}


def _image_names(imgs, scene_files, by_name):
    """{part name: scene name} of a part's images (`imgs` {name: filepath}) merged into a scene whose images are
    `scene_files` {name: filepath, None when not known}. A library part's builder takes an image by name: shared. A
    model's import is appended from the cast stage's kept import (`cast._append`): each image takes the lowest free
    number, and one whose new name is `<x>.NNN` where `x` was in the scene before with the same filepath is that one
    (the appended copy remapped and removed, its name free again). Measured on the bench: a second member's `hair.png`
    is the first's; Rin's `body_skin.png`, its name taken by Patchouli's file, is `body_skin.png.001`, and each further
    Rin member's takes the next number."""
    if by_name:
        return {n: n for n in imgs}
    have = set(scene_files)
    out = {}
    for n, f in imgs.items():
        new = unique(n, have)
        m = _APPENDED.fullmatch(new)
        if m and f is not None and scene_files.get(m.group(1)) == f:
            out[n] = m.group(1)
            continue
        have.add(new)
        out[n] = new
    return out



def _name(x):
    """A datablock's name in a list of names or of records (the scene file's materials)."""
    return x["name"] if isinstance(x, dict) else x


def _order(name):
    """A base name, then its number (none first): the order Blender gave them when one part made them in turn."""
    m = _SUFFIX.match(name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def unique(name, taken):
    """The name Blender 4.2 gives a new or appended datablock called `name` where `taken` are its kind's names: the
    name itself when free, else its base (the name less a `.NNN`) with the lowest free number."""
    if name not in taken:
        return name
    m = _SUFFIX.match(name)
    base = m.group(1) if m else name
    i = 1
    while f"{base}.{i:03d}" in taken:
        i += 1
    return f"{base}.{i:03d}"


def isolate(own, before):
    """Names a part's datablocks would have had, made alone: `own` {kind: [names the part made]}, `before` {kind:
    names the scene held when it began}. Where the scene's names took a base the part's names share (a model's
    `Key.012` because eleven came before it), the part's of that base are numbered again from the base, in their
    order: {kind: {name: isolated name}} for those that change."""
    out = {}
    for kind, names in own.items():
        prior = before.get(kind, set())
        bases = {_order(n)[0] for n in prior}
        groups = {}
        for n in names:
            groups.setdefault(_order(n)[0], []).append(n)
        for base, ns in groups.items():
            if base not in bases:
                continue
            for i, n in enumerate(sorted(ns, key=_order)):
                new = base if i == 0 else f"{base}.{i:03d}"
                if new != n:
                    out.setdefault(kind, {})[n] = new
    return out


# ------------------------------------------------------------------------------------------------- renaming
def rename(doc, names):
    """Rename datablocks in a scene file's `doc` (a fragment or a whole scene) in place: `names` {kind: {old: new}};
    every place the format names one follows (an object's data, parent, collections, constraint targets; a mesh's or
    curve's shape keys; animation owners, actions, NLA strips; collections' children and objects; view layers'
    collections; the scene's camera; every `{"id_type", "name"}` reference: drivers' targets, constraints' and
    modifiers' settings, custom properties)."""
    if not any(names.values()):
        return doc

    def rn(kind, n):
        if n is None or kind is None:
            return n
        return names.get(kind, {}).get(n, n)

    for o in doc.get("objects", []):
        o["name"] = rn("objects", o["name"])
        o["data"] = rn(DATA_KINDS.get(o.get("type")), o.get("data"))
        o["parent"] = rn("objects", o.get("parent"))
        o["collections"] = [rn("collections", c) for c in o.get("collections", [])]
        cons = list(o.get("constraints", []))
        for pb in (o.get("pose") or {}).get("bones", []):
            cons += pb.get("constraints", [])
        for c in cons:
            c["target"] = rn("objects", c.get("target"))
        for s in o.get("material_slots", []):
            s["material"] = rn("materials", s.get("material"))
    for kind in LISTED[1:]:
        for e in doc.get(kind, []):
            e["name"] = rn(kind, e["name"])
            if "shape_keys" in e:
                e["shape_keys"] = rn("shape_keys", e["shape_keys"])
            if "materials" in e:                       # a mesh's or curve's own material list
                e["materials"] = [rn("materials", x) for x in e["materials"]]
    for a in doc.get("anim", []):
        a["owner"]["name"] = rn(a["owner"]["collection"], a["owner"]["name"])
        a["action"] = rn("actions", a.get("action"))
        todo = [s for t in a.get("nla_tracks", []) for s in t["strips"]]
        while todo:
            s = todo.pop()
            s["action"] = rn("actions", s.get("action"))
            todo += s.get("strips", [])
    for c in doc.get("collections", []):
        c["name"] = rn("collections", c["name"])
        c["children"] = [rn("collections", x) for x in c.get("children", [])]
        c["objects"] = [rn("objects", x) for x in c.get("objects", [])]
        if "parents" in c:
            c["parents"] = [rn("collections", x) for x in c["parents"]]
    for v in doc.get("view_layers", []):
        v["layer_collections"] = {rn("collections", k): x for k, x in v.get("layer_collections", {}).items()}
    sc = doc.get("scene")
    if sc:
        sc["camera"] = rn("objects", sc.get("camera"))
        for m in sc.get("markers", []):
            m["camera"] = rn("objects", m.get("camera"))
    for k in ("materials", "node_groups", "images"):
        if k in doc:                                    # names, or records (the scene file's materials)
            doc[k] = [dict(x, name=rn(k, x["name"])) if isinstance(x, dict) else rn(k, x) for x in doc[k]]
    if "root" in doc:
        doc["root"] = rn("objects", doc["root"])

    def walk(x):
        if isinstance(x, dict):
            if "id_type" in x and "name" in x and len(x) <= 3:
                x["name"] = rn(ID_KINDS.get(x["id_type"]), x["name"])
                return
            for k, v in x.items():
                if k not in ("fcurves", "arrays"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for k in ("objects", "armatures", "meshes", "shape_keys", "curves", "cameras", "lights", "anim"):
        walk(doc.get(k, []))
    return doc


def rename_refs(value, names):
    """A maker's encoded return value (part.json `returns`: `{"$id": [collection, name]}` for a datablock, `{"$tuple":
    [...]}`) with its datablocks renamed (`names` {kind: {old: new}}, the kinds being bpy.data's collections)."""
    if isinstance(value, dict):
        if "$id" in value and len(value) == 1:
            coll, n = value["$id"]
            return {"$id": [coll, names.get(coll, {}).get(n, n)]}
        return {k: rename_refs(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [rename_refs(v, names) for v in value]
    return value


def decode(value, get, names=None):
    """A maker's return value from part.json `returns`: each `{"$id": [collection, name]}` is `get(collection, name)`
    after `names` (a merge's mapping {kind: {part name: scene name}}), `{"$tuple": [...]}` a tuple, lists and dicts
    kept: the native backend's `sc.part` answers with it what Blender's maker answered."""
    if isinstance(value, dict):
        if "$id" in value and len(value) == 1:
            coll, n = value["$id"]
            return get(coll, (names or {}).get(coll, {}).get(n, n))
        if "$tuple" in value and len(value) == 1:
            return tuple(decode(v, get, names) for v in value["$tuple"])
        return {k: decode(v, get, names) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, get, names) for v in value]
    return value


def references(doc):
    """{kind: sorted names} a fragment names but does not hold (a constraint aiming at another part's object, a
    driver reading one): what must be in the scene before the part is merged."""
    held = {k: {e["name"] for e in doc.get(k, [])} for k in LISTED}
    held["collections"] = {c["name"] for c in doc.get("collections", [])}
    for k in ("materials", "node_groups", "images"):
        held[k] = {_name(x) for x in doc.get(k, [])}
    out = {}

    def need(kind, n):
        if kind is not None and n is not None and n not in held.get(kind, set()):
            out.setdefault(kind, set()).add(n)

    for o in doc.get("objects", []):
        need("objects", o.get("parent"))
        need(DATA_KINDS.get(o.get("type")), o.get("data"))
        for c in o.get("constraints", []) + [c for pb in (o.get("pose") or {}).get("bones", []) for c in pb["constraints"]]:
            need("objects", c.get("target"))
        for s in o.get("material_slots", []):
            need("materials", s.get("material"))

    def walk(x):
        if isinstance(x, dict):
            if "id_type" in x and "name" in x and len(x) <= 3:
                need(ID_KINDS.get(x["id_type"]), x["name"])
                return
            for k, v in x.items():
                if k not in ("fcurves", "arrays"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for k in ("objects", "armatures", "meshes", "shape_keys", "curves", "cameras", "lights", "anim"):
        walk(doc.get(k, []))
    return {k: sorted(v) for k, v in out.items() if k in ID_KINDS.values()}


# ------------------------------------------------------------------------------------------------- matrices
def _mat(flat16):
    return np.asarray(flat16, float).reshape(4, 4)


def _euler(angles, order):
    """Blender's Euler matrix: the axes applied in `order`'s order (XYZ: X first)."""
    rot = {}
    for axis, a in zip("XYZ", angles):
        c, s = math.cos(a), math.sin(a)
        rot[axis] = {"X": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
                     "Y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                     "Z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
    m = np.eye(3)
    for axis in order:
        m = rot[axis] @ m
    return m


def _quat(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def basis(o):
    """An object record's local matrix from its channels (location, rotation in its mode, scale; deltas left out: a
    part's root has none)."""
    mode = o.get("rotation_mode", "XYZ")
    if mode == "QUATERNION":
        R = _quat(o["rotation_quaternion"])
    elif mode == "AXIS_ANGLE":
        a, x, y, z = (float(v) for v in o["rotation_axis_angle"])
        h = a / 2.0
        n = math.sqrt(x * x + y * y + z * z) or 1.0
        R = _quat((math.cos(h), *(math.sin(h) * v / n for v in (x, y, z))))
    else:
        R = _euler(o["rotation_euler"], mode)
    M = np.eye(4)
    M[:3, :3] = R * np.asarray(o.get("scale", (1, 1, 1)), float)
    M[:3, 3] = o.get("location", (0, 0, 0))
    return M


PLACEMENT = ("location", "rotation_mode", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale",
             "parent", "parent_type", "parent_bone", "matrix_parent_inverse")


def placement_of(obj):
    """The fields of an object record a stage's placement sets (`PLACEMENT`), and its world matrix."""
    out = {k: copy.deepcopy(obj[k]) for k in PLACEMENT if k in obj}
    out["matrix_world"] = list(obj["matrix_world"])
    return out


# ------------------------------------------------------------------------------------------------- the merge
def merge(scene, part, name_map=None, placement=None):
    """Merge `part` (a Part or its folder) into `scene` (a Scene or a scene file's folder): (the scene, {kind: {name in
    the part: name in the scene}}).

    Names: `name_map` {kind: {name: new}} first (a stage's own renames), then every datablock the scene already has a
    name of takes the lowest free number of its base, in the part's order (`Part.names`); node groups, and a library
    part's materials and images (`part.json` `materials: "by_name"`), are shared by name instead; a model's images
    are named as the cast stage's append names them (`_image_names`; the paths in the scene's `image_files`). A
    record's generic properties carry its name too (`props.name`): it is the name the merge gives.
    `placement` (the root's fields `PLACEMENT`, or `matrix_world` alone) puts the part's root where the stage puts it:
    its fields are the root's, and every object of the part moves by the root's world matrix against the one it had
    when dumped (a parent named there is looked up in the scene). The part's records are consumed (renamed and moved
    in place)."""
    if not isinstance(scene, Scene):
        scene = Scene.read(scene)
    if not isinstance(part, Part):
        part = Part.read(part)
    frag = part.scene.doc
    taken = scene.taken()
    by_name = part.meta.get("materials") == "by_name"
    mapping = {}
    for kind, names in part.names().items():
        have = taken.setdefault(kind, set())
        forced = (name_map or {}).get(kind, {})
        for n in names:
            if n in forced:
                new = forced[n]
                if new in have and kind not in SHARED:
                    raise ValueError(f"merge: {kind} {new!r} (for {n!r}) is taken")
            elif kind in SHARED or (kind == "materials" and by_name):
                new = n
            else:
                new = unique(n, have)
            have.add(new)
            if new != n:
                mapping.setdefault(kind, {})[n] = new
    imgs, ids = _capture(part)                          # in the bake's capture, not the fragment
    have = taken.setdefault("images", set())
    files = scene.doc.setdefault("image_files", {})     # the paths of the images parts brought (a scene's own: unknown)
    for n, new in _image_names(imgs, {x: files.get(x) for x in have}, by_name).items():
        if new not in have:
            have.add(new)
            files[new] = imgs[n]
        if new != n:
            mapping.setdefault("images", {})[n] = new
    scene_ids = scene.doc.setdefault("material_ids", {})   # mmd_tools' ids of the materials parts brought
    new_ids = _material_ids(ids, part.meta.get("kind"), mapping, scene_ids)
    if part.meta.get("kind") == "model" and new_ids:
        mapping["material_ids"] = new_ids               # {scene name: id}: the capture's records take them
    for n, i in new_ids.items():
        scene_ids.setdefault(n, i)
    frag["images"] = list(imgs)
    rename(frag, mapping)
    for kind in LISTED:
        for e in frag.get(kind, []):
            p = e.get("props")
            if isinstance(p, dict) and "name" in p:
                p["name"] = e["name"]
    root = mapping.get("objects", {}).get(part.meta.get("root"), part.meta.get("root"))
    if placement is not None and root is not None:
        _place(scene, frag, root, part.meta.get("root_world"), placement)
    _append(scene, part.scene)
    return scene, mapping


def _f32(v):
    """A placement channel as Blender stores it (float32), a parent's name as it is."""
    if isinstance(v, (list, tuple)):
        return [float(np.float32(x)) for x in v]
    return float(np.float32(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else copy.deepcopy(v)


def _world(scene, objs, r):
    """An object record's world matrix from its own channels (its parent's stored world, its parent inverse)."""
    L = _mat(r.get("matrix_parent_inverse", np.eye(4).ravel())) @ basis(r)
    if r.get("parent"):
        par = objs.get(r["parent"]) or next((o for o in scene.doc["objects"] if o["name"] == r["parent"]), None)
        if par is None:
            raise ValueError(f"merge: {r['name']}'s parent {r['parent']!r} is in neither the scene nor the part")
        return _mat(par["matrix_world"]) @ L
    return L


def _place(scene, frag, root, root_world, placement):
    """Put the root where `placement` says (its channels as Blender stores them, float32) and move the part's objects
    by the CHANGE of placement: their world matrices (and their generic `props`' copies: the root's channels,
    `matrix_basis`, `matrix_local`; everyone's `matrix_world` and `dimensions`, which follow the world scale). A part
    whose stored root world is not its channels' (an import Blender did not evaluate: a model) keeps its stored
    matrices, as Blender's stage, which sets the channels without evaluating, leaves them."""
    objs = {o["name"]: o for o in frag["objects"]}
    r = objs[root]
    stored = _mat(root_world if root_world is not None else r["matrix_world"])
    W0 = _world(scene, objs, r)
    for k in PLACEMENT:
        if k in placement:
            r[k] = _f32(placement[k])
    B = basis(r)
    L = _mat(r.get("matrix_parent_inverse", np.eye(4).ravel())) @ B
    if "location" in placement or "rotation_euler" in placement or "parent" in placement:
        W = _world(scene, objs, r)
    else:
        W = _mat(placement["matrix_world"])
    evaluated = np.allclose(stored, W0, atol=1e-6)       # else not evaluated at its channels: its matrices stay
    p = r.get("props")
    if p is not None:
        for k in PLACEMENT:
            if k in placement and k in p:
                v = placement[k]
                p[k] = ({"id_type": "OBJECT", "name": v} if v else None) if k == "parent" else _f32(v)
        if evaluated:
            p["matrix_basis"] = [float(x) for x in B.ravel()]
            p["matrix_local"] = [float(x) for x in L.ravel()]
    if not evaluated:
        return
    if np.array_equal(W, W0):                            # placed where its maker placed it: nothing moves
        return
    D = W @ np.linalg.inv(W0)
    for o in frag["objects"]:
        old = _mat(o["matrix_world"])
        new = D @ old
        o["matrix_world"] = [float(x) for x in new.ravel()]
        p = o.get("props")
        if p is None:
            continue
        if "matrix_world" in p:
            p["matrix_world"] = o["matrix_world"]
        if "dimensions" in p:
            s0, s1 = np.linalg.norm(old[:3, :3], axis=0), np.linalg.norm(new[:3, :3], axis=0)
            p["dimensions"] = [float(d * b / a) if a > 0 else d for d, a, b in zip(p["dimensions"], s0, s1)]


def _append(scene, frag):
    """Add a renamed fragment's records and key arrays to the scene's."""
    d, f = scene.doc, frag.doc
    nf, nk, ne = len(d["fcurves"]), scene.count("key_frame"), scene.count("key_ext_f32")
    for fc in f["fcurves"]:
        fc["keys"] = [fc["keys"][0] + nk, fc["keys"][1]]
        if fc.get("ext") is not None:
            fc["ext"] += ne
    d["fcurves"].extend(f["fcurves"])
    for k in ARRAYS:
        scene.arrays[k].extend(frag.arrays[k])
    for a in f.get("actions", []):
        a["fcurves"] = [i + nf for i in a["fcurves"]]
    owners = {(a["owner"]["collection"], a["owner"]["name"], a["owner"].get("embedded")) for a in d["anim"]}
    for a in f.get("anim", []):
        key = (a["owner"]["collection"], a["owner"]["name"], a["owner"].get("embedded"))
        if key in owners:                         # a datablock shared by name (a library material): the scene's stays
            continue
        for dr in a.get("drivers", []):
            dr["fcurve"] += nf
        todo = [s for t in a.get("nla_tracks", []) for s in t["strips"]]
        while todo:
            s = todo.pop()
            s["fcurves"] = [i + nf for i in s.get("fcurves", [])]
            todo += s.get("strips", [])
        d["anim"].append(a)
    for k in LISTED:
        d.setdefault(k, []).extend(f.get(k, []))
    colls = {c["name"]: c for c in d["collections"]}
    scene_coll = d["collections"][0]["name"] if d["collections"] else None
    for c in sorted(f.get("collections", []), key=lambda c: bool(c.get("own"))):
        have = colls.get(c["name"])
        if c.get("own") or have is None:            # the part's own, or a stage's the stage makes when it first links
            rec = {k: c[k] for k in ("name", "children", "objects", "hide_render", "hide_viewport", "hide_select")}
            d["collections"].append(rec)
            colls[rec["name"]] = rec
            if not c.get("own") and scene_coll is not None:       # into the scene's (build.collection)
                colls[scene_coll]["children"].append(rec["name"])
            for v in d.get("view_layers", []):
                lc = (c.get("layer_collection") or
                      {"exclude": False, "hide_viewport": False, "holdout": False, "indirect_only": False})
                v["layer_collections"][rec["name"]] = dict(lc)
        else:
            have["objects"].extend(x for x in c["objects"] if x not in have["objects"])
            have["children"].extend(x for x in c["children"] if x not in have["children"])
    for k in ("materials", "node_groups", "images"):
        if k in f:
            have = d.setdefault(k, [])
            seen = {_name(x) for x in have}
            have.extend(x for x in f[k] if _name(x) not in seen)       # one shared by name: the scene's stays


def merge_all(base, items):
    """Merge parts in the build's order into `base` (a Scene or folder): `items` [(part folder or Part, name_map,
    placement)]. Returns (scene, [mapping of each], seconds reading, seconds merging)."""
    scene = base if isinstance(base, Scene) else Scene.read(base)
    t_read = t_merge = 0.0
    maps = []
    for folder, name_map, placement in items:
        t0 = time.perf_counter()
        part = folder if isinstance(folder, Part) else Part.read(folder)
        t1 = time.perf_counter()
        _, m = merge(scene, part, name_map, placement)
        t_merge += time.perf_counter() - t1
        t_read += t1 - t0
        maps.append(m)
    return scene, maps, t_read, t_merge


# ------------------------------------------------------------------------------------------------- the key
def _module_file(root, name):
    p = root.joinpath(*name.split("."))
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return None


def code_of(reached, root=None, memo=None):
    """The fingerprint of the code a part was made by, from the source files alone (no import: it runs without
    Blender): `reached` [[module, top-level name or None]] is what `mkmmd.cache.reach` found from the part's makers
    when Blender dumped it (part.json `code_reach`); each is read again from its file as mkmmd.cache reads it (without
    docstrings) and taken as `ast.unparse` writes it (Blender's Python and this one differ in `ast.dump`, not in the
    code `unparse` writes; a comment or the layout does not count). An edit to any of them changes it; a name that is
    gone, or a module, gives None (the part is stale). A helper an edited function now calls is caught by that
    function's own edit. `memo` ({file|mtime|size: {name: hash}}, kept by the caller between builds): a file not
    changed since is not read again (a check of every part is then a stat a module)."""
    from .. import cache as CA
    root = Path(root) if root is not None else Path(CA.__file__).resolve().parent.parent     # where mkmmd is imported from
    memo = {} if memo is None else memo
    files, parts = {}, []
    for m, n in reached:
        if m not in files:
            path = _module_file(root, m)
            if path is None:
                return None
            st = path.stat()
            files[m] = (str(path), st.st_mtime_ns, st.st_size, memo.setdefault(f"{path}|{st.st_mtime_ns}|{st.st_size}", {}))
        path, mtime, size, known = files[m]
        k = "" if n is None else n
        if k not in known:
            tree, defs = CA._parse(path, mtime, size)
            known[k] = None if n is not None and n not in defs else hashlib.sha256("\n".join(
                ast.unparse(x) for x in ([tree] if n is None else defs[n])).encode("utf-8")).hexdigest()
        if known[k] is None:
            return None
        parts.append([m, n, known[k]])
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:32]


# A table's keys that place the part: the stage's, not the part's.
PLACING = {"set": {"at", "yaw"}, "prop": {"at", "yaw", "rot", "place", "parent"}, "cast": {"at", "yaw", "parent", "shows"},
           "model": {"at", "yaw", "parent", "shows"}}


def unplaced(kind, table, files=()):
    """`table` less what places the part (`PLACING`; a library prop's `scale` is its root's, a PMX prop's is its
    import's): what makes it. Two tables with the same `unplaced` make the same part."""
    skip = set(PLACING.get(kind, ()))                   # a kind no stage places (motion, lut, material): all of it
    if kind == "prop" and not str(table.get("card", "")).startswith("pmx:") and not any(
            str(f).lower().endswith((".pmx", ".pmd")) for f in files):
        skip.add("scale")
    return {k: v for k, v in table.items() if k not in skip}


def key(kind, table, code, files=(), palette=None, clock=None, versions=None, memo=None):
    """A part's key: its table less what places it (`unplaced`), the contents of the files it names, the code that
    makes it (`code_of`), the palette its builder colours by, the scene's clock (frame range, fps, frame0: builders
    key their motion on it) and the versions of Blender and mmd_tools. `memo`: as `code_of`'s, a file's fingerprint
    kept by its size and time."""
    from .. import cache as CA
    t = unplaced(kind, table, files)
    memo = {} if memo is None else memo
    ids = []
    for f in files:
        st = os.stat(f)
        known = memo.setdefault(f"{f}|{st.st_mtime_ns}|{st.st_size}", {})
        if "sha1" not in known:
            known["sha1"] = CA.fingerprint(f)
        ids.append({"file": Path(f).name, "sha1": known["sha1"]})         # what mkmmd.cache.key makes of a Path
    return CA.key("part", FORMAT, kind, t, ids, code, palette or {}, clock or {}, versions or {})


MEMO_FILE = ".code_memo.json"
_MEMOS = {}                                             # parts folder -> its memo, read once a process


def memo_of(parts_dir):
    """The part cache's memo of code and file fingerprints ({"<file>|<mtime_ns>|<size>": {name: hash, "sha1": ...}},
    `code_of`'s and `key`'s), read once a process from `<parts_dir>/.code_memo.json` and kept by `fresh`: a warm build
    stats each module and file and reads nothing else; a file that changed is read again (its new size or time is a
    new entry)."""
    p = os.path.abspath(parts_dir)
    if p not in _MEMOS:
        try:
            with open(os.path.join(p, MEMO_FILE), encoding="utf-8") as fh:
                _MEMOS[p] = json.load(fh)
        except (OSError, ValueError):
            _MEMOS[p] = {}
    return _MEMOS[p]


def _entries(memo):
    return len(memo) + sum(len(v) for v in memo.values())


def save_memo(parts_dir, memo):
    """Write the memo back (only the entries of each file as it is now), replacing the file in one step."""
    now = {}
    for k in memo:
        path = k.rsplit("|", 2)[0]
        if path not in now:
            try:
                st = os.stat(path)
                now[path] = f"{path}|{st.st_mtime_ns}|{st.st_size}"
            except OSError:
                now[path] = None
    keep = {k: v for k, v in memo.items() if now.get(k.rsplit("|", 2)[0]) == k}
    out = os.path.join(parts_dir, MEMO_FILE)
    tmp = f"{out}.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(keep, fh)
        os.replace(tmp, out)
    except OSError:
        pass                                            # a read-only cache: the next build reads the code again


def fresh(meta, table, files=(), palette=None, clock=None, versions=None, root=None, memo=None, parts_dir=None):
    """Whether the part `meta` (part.json) is what Blender would make now for `table`: its code read again from the
    source (`code_of` its `code_reach`) and the key made again equal its key, and every part it was made on top of
    (`deps` {"<kind>_<name>": key}: a motion made on its model) still the one in `parts_dir` with that key. `memo`:
    `code_of`'s and `key`'s; with `parts_dir`, the part cache's own (`memo_of`, kept on disk between builds)."""
    disk = parts_dir is not None and os.path.isdir(parts_dir)
    if disk:
        memo = memo_of(parts_dir)
        n = _entries(memo)
    code = code_of(meta.get("code_reach") or [], root, memo)
    k = None if code is None else key(meta["kind"], table, code, files, palette, clock, versions, memo)
    if disk and _entries(memo) != n:
        save_memo(parts_dir, memo)
    if k is None or k != meta.get("key"):
        return False
    for dep, k in (meta.get("deps") or {}).items():
        p = os.path.join(parts_dir, dep, "part.json") if parts_dir else None
        if p is None or not os.path.exists(p):
            return False
        with open(p, encoding="utf-8") as fh:
            if json.load(fh).get("key") != k:
                return False
    return True


def folder(cache):
    """The build's part cache: `$MK_PARTS` when set (a test, a bed), else `<cache>/parts` (`cache` the build's
    `ctx.cache`, the project's `<root>/.mk/cache`). A part is `folder(cache)/<kind>_<name>/`."""
    return os.environ.get("MK_PARTS") or os.path.join(cache, "parts")



# ------------------------------------------------------------------------------------------------- comparing scenes
def compare(a, b, tol=1e-5, ignore=()):
    """Compare two scene files (Scenes or folders) record by record, by name: {"only_a": {kind: names},
    "only_b": ..., "diffs": [(kind, name, path, a value, b value)], "same": {kind: count}}. An action's or an
    animation's F-curves are compared by their content (path, index, flags, keys); floats within `tol`."""
    if not isinstance(a, Scene):
        a = Scene.read(a)
    if not isinstance(b, Scene):
        b = Scene.read(b)
    out = {"only_a": {}, "only_b": {}, "diffs": [], "same": {}}
    ign = set(ignore)
    for kind in LISTED + ("collections", "anim"):
        ka = {_rec_key(kind, e): e for e in a.doc.get(kind, [])}
        kb = {_rec_key(kind, e): e for e in b.doc.get(kind, [])}
        oa, ob = sorted(set(ka) - set(kb), key=str), sorted(set(kb) - set(ka), key=str)
        if oa:
            out["only_a"][kind] = oa
        if ob:
            out["only_b"][kind] = ob
        same = 0
        for k in sorted(set(ka) & set(kb), key=str):
            before = len(out["diffs"])
            _diff(kind, k, _resolve(kind, ka[k], a), _resolve(kind, kb[k], b), "", out["diffs"], tol, ign)
            same += len(out["diffs"]) == before
        out["same"][kind] = same
    for field in ("scene",):
        _diff("scene", "scene", a.doc.get(field), b.doc.get(field), "", out["diffs"], tol, ign)
    la = {v["name"]: v["layer_collections"] for v in a.doc.get("view_layers", [])}
    lb = {v["name"]: v["layer_collections"] for v in b.doc.get("view_layers", [])}
    _diff("view_layers", "", la, lb, "", out["diffs"], tol, ign)
    return out


def _rec_key(kind, e):
    if kind == "anim":
        o = e["owner"]
        return f"{o['collection']}/{o['name']}" + (f"/{o['embedded']}" if o.get("embedded") else "")
    return e["name"]


def _curve(scene, i):
    fc = dict(scene.doc["fcurves"][i])
    s, n = fc.pop("keys")
    ext = fc.pop("ext")
    fc["key_frame"] = scene.array("key_frame")[s:s + n]
    fc["key_value"] = scene.array("key_value")[s:s + n]
    fc["key_interp"] = scene.array("key_interp")[s:s + n]
    if ext is not None:
        fc["key_ext_f32"] = scene.array("key_ext_f32")[ext:ext + n]
        fc["key_ext_u8"] = scene.array("key_ext_u8")[ext:ext + n]
    return fc


def _resolve(kind, e, scene):
    """A record with its F-curve indices replaced by the curves themselves (index-free, so two files compare)."""
    if kind == "actions":
        e = dict(e)
        e["fcurves"] = {f"{c['data_path']}[{c['array_index']}]": c for c in (_curve(scene, i) for i in e["fcurves"])}
    elif kind == "anim":
        e = copy.copy(e)
        e["drivers"] = {f"{d['fcurve_rec']['data_path']}[{d['fcurve_rec']['array_index']}]": d for d in
                        ({**dr, "fcurve_rec": _curve(scene, dr["fcurve"]), "fcurve": None} for dr in e.get("drivers", []))}
        tracks = []
        for t in e.get("nla_tracks", []):
            t = dict(t)
            t["strips"] = [_strip(s, scene) for s in t["strips"]]
            tracks.append(t)
        e["nla_tracks"] = tracks
    elif kind == "collections":
        e = dict(e)
        e["objects"] = sorted(e.get("objects", []))
        e["children"] = sorted(e.get("children", []))
    elif kind == "objects":
        e = dict(e)
        e["collections"] = sorted(e.get("collections", []))
    return e


def _strip(s, scene):
    s = dict(s)
    s["fcurves"] = [_curve(scene, i) for i in s.get("fcurves", [])]
    s["strips"] = [_strip(x, scene) for x in s.get("strips", [])]
    return s


def _diff(kind, name, x, y, path, out, tol, ign):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        xa, ya = np.asarray(x), np.asarray(y)
        if xa.shape != ya.shape:
            out.append((kind, name, path, f"shape {xa.shape}", f"shape {ya.shape}"))
        elif xa.dtype.kind == "f":
            bad = np.abs(xa.astype(float) - ya.astype(float)) > tol
            if bad.any():
                i = int(np.argmax(bad.ravel()))
                out.append((kind, name, f"{path}[{i}] ({int(bad.sum())} of {bad.size})", float(xa.ravel()[i]),
                            float(ya.ravel()[i])))
        elif not np.array_equal(xa, ya):
            i = int(np.argmax((xa != ya).ravel()))
            out.append((kind, name, f"{path}[{i}]", int(xa.ravel()[i]), int(ya.ravel()[i])))
        return
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y), key=str):
            if k in ign:
                continue
            if k not in x or k not in y:
                out.append((kind, name, f"{path}.{k}", x.get(k, "<absent>"), y.get(k, "<absent>")))
                continue
            _diff(kind, name, x[k], y[k], f"{path}.{k}", out, tol, ign)
        return
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append((kind, name, f"{path} (length)", len(x), len(y)))
            return
        if x and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x) and \
                all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in y):
            xa, ya = np.asarray(x, float), np.asarray(y, float)
            bad = np.abs(xa - ya) > tol
            if bad.any():
                i = int(np.argmax(bad))
                out.append((kind, name, f"{path}[{i}]", x[i], y[i]))
            return
        for i, (u, v) in enumerate(zip(x, y)):
            _diff(kind, name, u, v, f"{path}[{i}]", out, tol, ign)
        return
    if isinstance(x, float) or isinstance(y, float):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) \
                and not isinstance(y, bool) and abs(x - y) <= tol:
            return
    if x != y:
        out.append((kind, name, path, x, y))


def summary(report, limit=20):
    """A short text of `compare`'s report: names on one side only, and the differences grouped by kind and field (a
    list index left out), each with how many and a first example."""
    lines = []
    for side in ("only_a", "only_b"):
        for kind, names in report[side].items():
            lines.append(f"{side} {kind}: {len(names)}: {names[:limit]}")
    groups = {}
    for kind, name, path, x, y in report["diffs"]:
        g = (kind, re.sub(r"\[\d+\]", "[]", path))
        groups.setdefault(g, []).append((name, path, x, y))
    for (kind, path), items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        name, p, x, y = items[0]
        lines.append(f"{kind} {path}: {len(items)} (e.g. {name} {p}: {str(x)[:80]} | {str(y)[:80]})")
    lines.append("same: " + ", ".join(f"{k} {v}" for k, v in report["same"].items()))
    return "\n".join(lines)
