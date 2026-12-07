"""The bake folder written without Blender (docs/native_build.md, "The native bake"; the design and the sorted table
of every record: ~/mk-scratch/native/specs/native_bake.md).

`assemble(scene_dir, parts, out_dir, project=...)` writes a whole `.bake` folder (specs/bake.md) from

- the scene as the stages left it (a scene file: `scene.json` and its key arrays) with the stages' hand-over beside it
  (`handover/`, mkmmd/native/scn_handover.py: the mesh dumps and material records of what a stage made or changed,
  kind iii: drawn here from the dumps, `_geom`),
- the parts' captures (`mkmmd/blender/part_dump.py`: each part's `lit.json`, `lit.bin`, `images/`, `meshes/`), merged
  in the build's order for their names (`mkmmd.native.parts.merge_all`),
- the scene's settings (`mkmmd.native.settings.records`: lit.view/film/render/eevee/world, workbench) and the view
  LUTs as parts of kind "lut" (`mkmmd/blender/scn_ext_bake.py`, made once per view by the part maker),
- `mkr-rig bend` for the bend fit and its self-check (v), `mkr-rig bake` for the per-frame rows and the by-frame
  meshes (`bakerows`), which reads its plan off the static bake.json written here (names, kinds, and placeholder
  offsets in Blender's order of bake.bin),
- and, while anything is not native, a bake Blender wrote of the same scene (`borrow`), each thing taken named in the
  report (`borrowed`); without one, a bake that needs it is an AssembleError naming it (BORROWED lists the kinds).

What is computed here: every record of bake.json (the clip, the cut, the shot table, the outputs, the look records of
every object with their materials and `baked`, Workbench's material records, the armatures, meshes and cameras the
clip shows and how, the lit meshes, materials, node groups and images, the scene-level records), and lit.bin's static
part: slices of the parts' blobs copied (no recomputation), a stage's mesh from its dump, the morph rows the clip
moves chosen, the bend fit composed, the images renumbered. Per-frame facts that decide which records exist (whether
a mesh shows on some frame, which shape keys move it, a driven node value on the export frame) come from the
evaluator (`mkmmd.native.rig`). No scene.glb: what reads it writes it (mkmmd/scene_glb.py). No Blender, no per-frame
or per-vertex Python loop.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import parts as NP

FLAT_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD"}    # styles.FLAT_TYPES
FLEX_TYPES = ("CURVE", "SURFACE", "FONT", "META")                                     # bake.FLEX_TYPES
EVALUATED = FLEX_TYPES                                                                # bake_lit.EVALUATED
UNDRAWN = {"CURVES": "a hair curves object", "POINTCLOUD": "a point cloud", "VOLUME": "a volume",
           "GPENCIL": "grease pencil", "GREASEPENCIL": "grease pencil"}
TEXT_GROUP = "mk_text_"
IMAGE_NODES = ("TEX_IMAGE", "TEX_ENVIRONMENT")
AXES3 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SIZES = {"f32": 4, "u16": 2, "u32": 4, "u8": 1}
DTYPES = {"f32": "<f4", "u16": "<u2", "u32": "<u4", "u8": "u1"}
_PATH = re.compile(r'^(?:node_tree\.)?nodes\["((?:[^"\\]|\\.)*)"\]\.(inputs|outputs)\[(\d+|"(?:[^"\\]|\\.)*")\]'
                   r'\.default_value$')
# Everything a native bake may still take from a Blender bake of the same scene (`borrow`), by kind
# (specs/native_bake.md; ~/mk-scratch/native/notes/borrowed.md per bed): kept in step with the code. A bake that needs
# none of them runs without `borrow`; one that needs one without it is an AssembleError naming it.
BORROWED = ("(vi) the view LUTs when assemble has no part maker (maker=); the scene-level records (lit.view/film/"
            "render/eevee/world, workbench) when the scene file has no scene settings",
            "(v) the bend fit of every skinned or shape-keyed lit mesh (attributes fan, bend and the bend record)",
            "(iii) what stages make or change after their parts: their lit meshes, materials, node groups and images, "
            "their meshes' material slots (perform's strings, yarn, wear's strap)",
            "materials of objects whose part captures no slots (parts made before 2026-12-04: curves)")


def borrowed():
    """What a native bake still takes from a Blender bake of the same scene, one line per kind (`BORROWED`): what a
    build without `borrow` (MK_NATIVE_BORROW) names when it refuses."""
    return list(BORROWED)


class AssembleError(RuntimeError):
    pass


class AssembleRefusal(AssembleError, NotImplementedError):
    """`mkr-rig bake` says it does not implement something the scene asks of it (a point expression, a kind): a
    refusal (`mkmmd.native.build.is_refusal`), so an auto build goes to Blender instead of failing."""


class _Borrow:
    """The Blender bake of the same scene a native bake takes what is not native yet from (`borrow`, or None), read
    when first needed; `take(kind, what)` records each thing taken in the report, or refuses without a bake."""

    def __init__(self, folder, report):
        self.folder = Path(folder) if folder is not None else None
        self.report = report
        self._doc = self._mm = None

    def __bool__(self):
        return self.folder is not None

    def take(self, kind, what):
        if self.folder is None:
            raise AssembleError(f"{kind}: {what} is not native yet and there is no Blender bake of the same scene to "
                                "borrow it from (borrow=, MK_NATIVE_BORROW)")
        got = self.report["borrowed"].setdefault(kind, [])
        if what not in got:
            got.append(what)

    @property
    def doc(self):
        if self._doc is None:
            if self.folder is None:
                return {"lit": {"meshes": [], "materials": {}, "groups": {}, "images": {}}, "by_frame": [],
                        "nodes": []}
            with open(self.folder / "bake.json", encoding="utf-8") as fh:
                self._doc = json.load(fh)
        return self._doc

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.memmap(self.folder / "lit.bin", np.uint8, "r")
        return self._mm


# ================================================================================================= the scene file
class _Scene:
    """What the assembler reads of a scene file's `scene.json`: objects by name in the scene's order, collections,
    animation (which properties are keyed or driven)."""

    def __init__(self, folder, doc=None):
        self.folder = Path(folder)
        if doc is None:
            with open(self.folder / "scene.json", encoding="utf-8") as fh:
                doc = json.load(fh)
        self.doc = d = doc                # read, never written (the build's model may hand its own)
        self.objects = {o["name"]: o for o in d["objects"]}
        self.colls = {c["name"]: c for c in d["collections"]}
        self.master = d["collections"][0]["name"]
        self.meshes = {m["name"]: m for m in d.get("meshes", [])}
        self.keys = {k["name"]: k for k in d.get("shape_keys", [])}
        self.cameras = {c["name"]: c for c in d.get("cameras", [])}
        self.curves = {c["name"]: c for c in d.get("curves", [])}
        self.lights = {c["name"]: c for c in d.get("lights", [])}
        self.order = self._order()
        self.parents = {}
        for c in d["collections"]:
            if c["name"] == self.master:
                continue                      # the scene's own collection is no datablock (bpy.data.collections)
            for ch in c["children"]:
                self.parents.setdefault(ch, []).append(c["name"])
        self.anim = {}
        for a in d.get("anim", []):
            o = a["owner"]
            self.anim[(o["collection"], o["name"], o.get("embedded"))] = a
        self.custom = d["scene"].get("custom") or {}

    def _order(self):
        """`scene.objects`' order: each collection's objects, then its children's, from the scene's collection."""
        out, seen = [], set()

        def walk(c):
            for o in c["objects"]:
                if o not in seen:
                    seen.add(o)
                    out.append(o)
            for ch in c["children"]:
                walk(self.colls[ch])
        walk(self.colls[self.master])
        return out

    def scene_json(self, key, default):
        try:
            return json.loads(self.custom.get(key) or default)
        except ValueError:
            return json.loads(default)

    def action_paths(self, owner):
        """Data paths an owner's active action keys (bake: `ad.action.fcurves`)."""
        a = self.anim.get(owner)
        if not a or not a.get("action"):
            return set()
        act = next((x for x in self.doc["actions"] if x["name"] == a["action"]), None)
        return {self.doc["fcurves"][i]["data_path"] for i in (act or {}).get("fcurves", [])}

    def anim_paths(self, *owners):
        """Data paths keyed (actions, NLA strips) or driven on these owners (bake_lit._anim_paths)."""
        out = set()
        fc = self.doc["fcurves"]
        acts = {x["name"]: x for x in self.doc["actions"]}
        for owner in owners:
            a = self.anim.get(owner)
            if not a:
                continue
            names = [a.get("action")] + [s.get("action") for t in a.get("nla_tracks", []) for s in t["strips"]]
            for n in names:
                if n in acts:
                    out.update(fc[i]["data_path"] for i in acts[n]["fcurves"])
            out.update(fc[dr["fcurve"]]["data_path"] for dr in a.get("drivers", []))
        return out

    def anim_keys(self, *owners):
        """(data path, array index) of the F-curves keyed (actions, NLA strips) or driven on these owners."""
        out = set()
        fc = self.doc["fcurves"]
        acts = {x["name"]: x for x in self.doc["actions"]}
        for owner in owners:
            a = self.anim.get(owner)
            if not a:
                continue
            names = [a.get("action")] + [s.get("action") for t in a.get("nla_tracks", []) for s in t["strips"]]
            idx = [i for nm in names if nm in acts for i in acts[nm]["fcurves"]] + [d["fcurve"] for d in
                                                                                  a.get("drivers", [])]
            out.update((fc[i]["data_path"], fc[i]["array_index"]) for i in idx)
        return out

    def drivers(self, owner):
        """[(data path, index)] of an owner's drivers."""
        a = self.anim.get(owner)
        fc = self.doc["fcurves"]
        return [(fc[dr["fcurve"]]["data_path"], fc[dr["fcurve"]]["array_index"]) for dr in (a or {}).get("drivers", [])]

    def keyed_hide(self, name):
        return "hide_render" in self.action_paths(("objects", name, None))

    def renders(self, o):
        return not o["hide_render"] or self.keyed_hide(o["name"])

    def collections_of(self, o):
        """styles._collections: the object's collections and every ancestor, in the order that walk meets them."""
        out, seen, todo = [], set(), [c for c in o["collections"] if c != self.master]
        while todo:
            c = todo.pop()
            if c in seen:
                continue
            seen.add(c)
            out.append(c)
            todo.extend(self.parents.get(c, []))
        return out

    def enabled(self):
        """bake_lit._enabled: the objects in collections a render of the (first) view layer includes."""
        lcs = self.doc["view_layers"][0]["layer_collections"]
        out, todo = set(), [self.master]
        while todo:
            c = todo.pop()
            lc = lcs.get(c, {})
            if lc.get("exclude") or self.colls[c].get("hide_render"):
                continue
            out.update(self.colls[c]["objects"])
            todo.extend(self.colls[c]["children"])
        return out

    def shape_keys_of(self, o):
        if o["type"] != "MESH" or not o.get("data"):
            return None
        k = self.meshes.get(o["data"], {}).get("shape_keys")
        return self.keys.get(k) if k else None

    def find_armature(self, o):
        """Object.find_armature: the first Armature modifier's armature, else an armature parent (deforming)."""
        for m in o.get("modifiers", []):
            if m["type"] == "ARMATURE":
                ob = (m["props"].get("object") or {}).get("name")
                if ob and self.objects.get(ob, {}).get("type") == "ARMATURE":
                    return ob
        p = o.get("parent")
        if p and o.get("parent_type") == "ARMATURE" and self.objects.get(p, {}).get("type") == "ARMATURE":
            return p
        return None

    def is_type(self, o):
        return any(m["type"] == "NODES" and (m["props"].get("node_group") or {}).get("name", "").startswith(TEXT_GROUP)
                   for m in o.get("modifiers", []))


def _record(S, o):
    """styles.record: (collections, sorted truthy custom properties; a group is left out)."""
    props = sorted(k for k, v in (o.get("custom") or {}).items()
                   if not k.startswith("_") and not isinstance(v, dict) and bool(v))
    return S.collections_of(o), props


def _kind(S, o):
    """bake_lit._kind on the scene file: ("static" | "skinned" | "by_frame", armature name, why)."""
    sk = S.shape_keys_of(o)
    blocks = {b["name"]: b for b in sk["blocks"]} if sk else {}
    if sk is not None and not sk.get("use_relative", True):
        return "by_frame", None, "absolute shape keys"
    if "mmd_sdef_skinning" in blocks and not blocks["mmd_sdef_skinning"].get("mute"):
        return "by_frame", None, "mmd_tools SDEF skinning"
    if o.get("props", {}).get("show_only_shape_key") and sk is not None:
        return "by_frame", None, "it shows only its active shape key"
    mods = [m for m in o.get("modifiers", []) if m["props"].get("show_render") and m["type"] != "PARTICLE_SYSTEM"]
    other = sorted({m["type"].lower() for m in mods if m["type"] != "ARMATURE"})
    if other:
        return "by_frame", None, "modifiers: " + ", ".join(other)
    arms = [m for m in mods if m["type"] == "ARMATURE" and (m["props"].get("object") or {}).get("name")
            and S.objects.get(m["props"]["object"]["name"], {}).get("type") == "ARMATURE"]
    if not arms:
        return ("by_frame", None, "deformed by its parent armature") if o.get("parent_type") == "ARMATURE" \
            else ("static", None, None)
    p = arms[0]["props"]
    why = ("two armature modifiers" if len(arms) > 1 else
           "preserve volume (dual quaternion skinning)" if p.get("use_deform_preserve_volume") else
           "bone envelopes" if p.get("use_bone_envelopes") or not p.get("use_vertex_groups", True) else
           "a masked armature modifier" if p.get("vertex_group") else
           "a multi-modifier armature" if p.get("use_multi_modifier") else None)
    return ("by_frame", None, why) if why else ("skinned", p["object"]["name"], None)


def _baked(S, o):
    """bake._baked: ("glb" | "by_frame" | None, why) for an object a look sorts."""
    if S.is_type(o):
        return None, "type (the text stage's): drawn by Blender"
    if o["type"] == "MESH":
        if any(m["type"] == "PARTICLE_SYSTEM" for m in o.get("modifiers", [])):
            raise AssembleError(f"object {o['name']!r}: particle systems are not in the scene file (their render type)")
        if any(m["props"].get("show_render") and m["type"] not in ("ARMATURE", "PARTICLE_SYSTEM")
               for m in o.get("modifiers", [])):
            return "by_frame", None
        return "glb", None
    if o["type"] in FLEX_TYPES:
        return "by_frame", None
    return None, f"a {o['type'].lower()} object"


def _visible(o):
    p = o["props"]
    return {"camera": p["visible_camera"], "shadow": p["visible_shadow"], "diffuse": p["visible_diffuse"],
            "glossy": p["visible_glossy"], "transmission": p["visible_transmission"],
            "volume_scatter": p["visible_volume_scatter"], "holdout": p.get("is_holdout", False),
            "shadow_catcher": p["is_shadow_catcher"]}


def _light_props(L):
    """bake_lit's `_props(light, skip=ID's own and node_tree)` of a light from its scene-file record."""
    from . import settings as ST
    struct = {"POINT": "PointLight", "SUN": "SunLight", "SPOT": "SpotLight", "AREA": "AreaLight"}[L["type"]]
    return ST.props(L, struct, skip=set(ST._props_of("ID")) | {"node_tree"})


def _object_rec(o):
    return {"color": list(o["props"]["color"]), "pass_index": o["props"]["pass_index"]}


def _ranges(flags):
    """[[k0, k1), ...] where `flags` is true (vectorised)."""
    f = np.concatenate([[False], np.asarray(flags, bool), [False]])
    d = np.flatnonzero(f[1:] != f[:-1])
    return [[int(a), int(b)] for a, b in zip(d[::2], d[1::2])]


# ================================================================================================= the parts
class _Part:
    """A part's capture under the scene's names (kind ii): its lit meshes by scene object name, its materials,
    node groups and images, its blob memory-mapped."""

    def __init__(self, folder, mapping):
        self.folder = Path(folder)
        with open(self.folder / "part.json", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        with open(self.folder / "lit.json", encoding="utf-8") as fh:
            self.lit = json.load(fh)
        p = self.folder / "lit.bin"
        self.bin = np.memmap(p, np.uint8, "r") if p.stat().st_size else np.zeros(0, np.uint8)
        ob, mt = mapping.get("objects", {}), mapping.get("materials", {})
        self.ob = lambda n: ob.get(n, n)
        self.mt = lambda n: mt.get(n, n) if n is not None else None
        self.meshes = {}
        for r in self.lit["meshes"]:
            r = dict(r, name=self.ob(r["name"]), materials=[self.mt(m) for m in r["materials"]],
                     armature=self.ob(r["armature"]) if r["armature"] else None)
            self.meshes[r["name"]] = r
        im = mapping.get("images", {})                   # a part's images renamed by the merge (Blender: per part)
        self.materials = {self.mt(k): _rename_doc(v, ob, im) for k, v in self.lit["materials"].items()}
        for n, i in mapping.get("material_ids", {}).items():     # mmd_tools' ids renumbered as cast._append does
            if n in self.materials:
                self.materials[n]["settings"]["mmd_material"]["material_id"] = i
        self.groups = {k: _rename_doc(v, ob, im) for k, v in self.lit["groups"].items()}
        self.images = {im.get(k, k): v for k, v in self.lit["images"].items()}
        self.objects = [self.ob(n) for n in self.meta["objects"]]
        self.mesh_dirs = {self.ob(k): self.folder / v for k, v in (self.meta.get("meshes") or {}).items()}
        self.objects_rec = {self.ob(k): dict(v, materials=[self.mt(m) for m in v.get("materials", [])])
                            for k, v in (self.lit.get("objects") or {}).items()}
        # an object's EVALUATED mesh (a static text's geometry nodes applied), given to the walk instead of its base;
        # its material slots are the evaluated mesh's (what its nodes set)
        self.eval_dirs = {self.ob(k): self.folder / v for k, v in (self.meta.get("meshes_eval") or {}).items()}
        self.eval_slots = {}
        for k, d in self.eval_dirs.items():
            with open(d / "mesh.json", encoding="utf-8") as fh:
                self.eval_slots[k] = [self.mt(m) for m in json.load(fh).get("materials") or []]
        self.mapping = mapping
        self._frag = None

    def _fragment(self):
        """What stage_work compares the scene's meshes with (the part's scene fragment, read when first asked: a
        build with a hand-over never asks): ({mesh: (vertices, key block names)}, {object: custom property names})."""
        if self._frag is None:
            with open(self.folder / "scene" / "scene.json", encoding="utf-8") as fh:
                frag = json.load(fh)
            me, ks = self.mapping.get("meshes", {}), self.mapping.get("shape_keys", {})
            keys = {ks.get(k["name"], k["name"]): [b["name"] for b in k["blocks"]] for k in frag.get("shape_keys", [])}
            self._frag = ({me.get(m["name"], m["name"]): (m["vertices"], keys.get(ks.get(m["shape_keys"],
                                                                                      m["shape_keys"])))
                           for m in frag.get("meshes", [])},
                          {self.ob(o["name"]): set(o.get("custom") or {}) for o in frag.get("objects", [])})
        return self._frag

    @property
    def frag_meshes(self):
        return self._fragment()[0]

    @property
    def frag_custom(self):
        return self._fragment()[1]


def _rename_doc(doc, ob, im=None):
    """A material or group record with the part's object and image names made the scene's (an Object pointer in a
    node's props: a Texture Coordinate node's object; an image node's image)."""
    if not ob and not im:
        return doc
    tree = doc.get("tree")
    for n in (tree or {}).get("nodes", []):
        o = n["props"].get("object")
        if isinstance(o, dict) and o.get("name") in ob:
            n["props"]["object"] = dict(o, name=ob[o["name"]])
        if im and n.get("image") in im:
            n["image"] = im[n["image"]]
        if im and isinstance(n["props"].get("image"), str) and n["props"]["image"] in im:
            n["props"]["image"] = im[n["props"]["image"]]
    return doc


# ================================================================================================= lit.bin
class _Blob:
    """lit.bin being written (bake_lit._Blob): arrays appended 16-byte aligned; a copy is a slice of a mapped blob."""

    def __init__(self, path=None):
        self.fh = open(path, "wb") if path is not None else io.BytesIO()   # None: in memory (fh.getvalue())
        self.size = 0

    def put_bytes(self, b):
        pad = -self.size % 16
        if pad:
            self.fh.write(b"\0" * pad)
            self.size += pad
        at = self.size
        self.fh.write(b)
        self.size += len(b)
        return at

    def put(self, arr, dt):
        return self.put_bytes(np.ascontiguousarray(arr, DTYPES[dt]).tobytes())

    def close(self):
        self.fh.close()


class _NullBlob:
    """A `_Blob` that keeps nothing (the candidate records written before the walk: their arrays come after it)."""
    size = 0

    def put_bytes(self, b):
        return 0

    def put(self, arr, dt):
        return 0

    def close(self):
        pass


def _slice(mm, offset, nbytes):
    return memoryview(mm[offset:offset + nbytes])


def _copy_geom(blob, mm, attrs, tris, nv, skip=("joints", "weights", "joints2", "weights2", "fan", "bend")):
    """A geometry's attributes and triangles copied from a blob `mm` (offsets in `attrs`, `tris`): (attrs, tris) with
    the new offsets; attributes sharing one array (an alias, `uv:` and `uv:NAME`) share it again."""
    out, done = {}, {}
    for k, spec in sorted(attrs.items(), key=lambda kv: kv[1]["offset"]):
        if k in skip:
            continue
        o = spec["offset"]
        if o not in done:
            done[o] = blob.put_bytes(_slice(mm, o, nv * spec["comp"] * SIZES[spec["type"]]))
        out[k] = dict(spec, offset=done[o])
    order = list(attrs)
    out = {k: out[k] for k in order if k in out}
    t = dict(tris, offset=blob.put_bytes(_slice(mm, tris["offset"], tris["count"] * 12)))
    return out, t


def _copy_skin(blob, mm, attrs, nv, out):
    for jk, wk in (("joints", "weights"), ("joints2", "weights2")):
        if jk in attrs:
            for k in (jk, wk):
                s = attrs[k]
                out[k] = dict(s, offset=blob.put_bytes(_slice(mm, s["offset"], nv * s["comp"] * SIZES[s["type"]])))


def _copy_bend(blob, mm, rec, nv, out_attrs):
    """A mesh's bend fit (attributes `fan`, `bend` and the `bend` record) copied from a bake's lit.bin."""
    a = rec["attributes"]
    out_attrs["fan"] = dict(a["fan"], offset=blob.put_bytes(_slice(mm, a["fan"]["offset"], nv * 4)))
    out_attrs["bend"] = dict(a["bend"], offset=blob.put_bytes(_slice(mm, a["bend"]["offset"], nv * 8)))
    b = rec["bend"]
    nb = {"fans": b["fans"]}
    for k in ("center", "ref", "other"):
        nb[k] = blob.put_bytes(_slice(mm, b[k], b["fans"] * 4))
    for k in ("corners", "edges", "faces"):
        x = b[k]
        nb[k] = {"count": x["count"], "offsets": blob.put_bytes(_slice(mm, x["offsets"], (x["count"] + 1) * 4)),
                 "items": blob.put_bytes(_slice(mm, x["items"], x["size"] * 4)), "size": x["size"]}
    return nb


def _copy_record(blob, mm, rec):
    """A whole lit mesh record of a bake (static or skinned) copied with its arrays: the record, new offsets."""
    rec = json.loads(json.dumps(rec))
    nv = rec["vertices"]
    attrs, tris = _copy_geom(blob, mm, rec["attributes"], rec["triangles"], nv)
    _copy_skin(blob, mm, rec["attributes"], nv, attrs)
    if rec.get("morphs"):
        m = rec["morphs"]
        m["deltas"] = blob.put_bytes(_slice(mm, m["deltas"], len(m["names"]) * nv * 12))
    if rec.get("bend"):
        rec["bend"] = _copy_bend(blob, mm, rec, nv, attrs)
    rec["attributes"], rec["triangles"] = attrs, tris
    return rec


# ================================================================================================= the material records
def _node_texture(tree, groups, seen):
    """bake._texture_node on a graph record: the first texture node (the active node is not in the capture), else one
    in a group."""
    for n in tree["nodes"]:
        if n["type"].startswith("TEX_") and n["type"] != "TEX_COORD":
            return n
    for n in tree["nodes"]:
        if n["type"] == "GROUP" and n["group"] and n["group"] not in seen and n["group"] in groups:
            seen.add(n["group"])
            found = _node_texture(groups[n["group"]]["tree"], groups, seen)
            if found is not None:
                return found
    return None


def _glb_image(doc):
    """bake._glb_image after plain_materials, on a graph record: an MMD material (its active output's Surface fed by a
    group) takes `mmd_base_tex`'s image; another, the image on the Principled BSDF's Base Color its output shows."""
    tree = doc["tree"]
    if tree is None or not doc["settings"].get("use_nodes", True):
        return None
    nodes = {n["name"]: n for n in tree["nodes"]}
    outs = [n for n in tree["nodes"] if n["type"] == "OUTPUT_MATERIAL" and n["props"].get("is_active_output")]
    if not outs:
        return None
    into = {(ln[2], ln[3]): (ln[0], ln[1]) for ln in tree["links"]}
    src = into.get((outs[0]["name"], "Surface"))
    if src is None:
        return None
    node = nodes[src[0]]
    if node["type"] == "GROUP":                      # plain_materials' Principled: mmd_base_tex as Base Color
        tex = nodes.get("mmd_base_tex")
        return tex["image"] if tex is not None and tex.get("image") else None
    if node["type"] != "BSDF_PRINCIPLED":
        return None
    src = into.get((node["name"], "Base Color"))
    return nodes[src[0]]["image"] if src and nodes[src[0]]["type"] == "TEX_IMAGE" else None


def _workbench_material(doc, groups, images):
    """bake._material: Workbench's record of a material from its capture."""
    s = doc["settings"]
    dc = s["diffuse_color"]
    out = {"alpha": round(float(dc[3]), 6), "color": [round(float(c), 6) for c in dc[:3]], "texture": "none"}
    if not s.get("use_nodes") or doc["tree"] is None:
        return out
    node = _node_texture(doc["tree"], groups, set())
    if node is None or node["type"] not in IMAGE_NODES or not node.get("image"):
        return out
    im = images[node["image"]]
    out.update(texture="glb" if _glb_image(doc) == node["image"] else "other", image=node["image"],
               cutoff=im["alpha_mode"] not in ("NONE", "CHANNEL_PACKED"), premul=im["alpha_mode"] == "PREMUL",
               srgb=im["colorspace"] == "sRGB", closest=node["props"].get("interpolation", "Linear") == "Closest",
               extension=node["props"].get("extension", "REPEAT"))
    return out


def _is_soft(docs):
    return any(n["type"] == "BSDF_TRANSPARENT" for d in docs if d and d["tree"] for n in d["tree"]["nodes"])


def _used(docs, groups, memo=None):
    """(groups, images, objects) the graphs reach, groups followed. `memo` ({}): each group's own reach, kept across
    calls on the same `groups` (a group is walked once however many graphs use it)."""
    memo = {} if memo is None else memo

    def reach(tree):
        gs, ims, obs = set(), set(), set()
        for n in tree["nodes"]:
            if n.get("image"):
                ims.add(n["image"])
            o = n["props"].get("object")
            if isinstance(o, dict) and o.get("name"):
                obs.add(o["name"])
            g = n.get("group")
            if g and g not in gs:
                gs.add(g)
                if g in groups:
                    if g not in memo:
                        memo[g] = (set(), set(), set())         # a group within itself: reached once
                        memo[g] = reach(groups[g]["tree"])
                    gs |= memo[g][0]
                    ims |= memo[g][1]
                    obs |= memo[g][2]
        return gs, ims, obs
    out = (set(), set(), set())
    for d in docs:
        if d and d.get("tree"):
            for a, b in zip(out, reach(d["tree"])):
                a |= b
    return out


def _channels(S, kind, owner, doc):
    """bake_lit._channels on the scene file: [(node, input/output socket record, io, path)] of the material's (or
    group's) sockets whose value is keyed or driven, in sorted path order."""
    owners = [(kind, owner, "node_tree"), (kind, owner, None)] if kind in ("materials", "worlds") else \
        [(kind, owner, None)]
    paths = S.anim_paths(*owners)
    nodes = {n["name"]: n for n in (doc.get("tree") or {}).get("nodes", [])}
    out = []
    for p in sorted(paths):
        m = _PATH.match(p)
        if m is None:
            continue
        node = nodes.get(re.sub(r"\\(.)", r"\1", m.group(1)))
        if node is None:
            continue
        socks = node["inputs"] if m.group(2) == "inputs" else node["outputs"]
        key = m.group(3)
        s = (socks[int(key)] if int(key) < len(socks) else None) if key.isdigit() else \
            next((x for x in socks if x["name"] == re.sub(r"\\(.)", r"\1", key[1:-1])), None)
        if s is not None and s.get("value") is not None:
            out.append((node["name"], s, "input" if m.group(2) == "inputs" else "output", p))
    return out


# ================================================================================================= values
def _values(sc, S, frames, hide, keys, objects, slots):
    """The evaluator's values the static part depends on (`sc`: an open `mkmmd.native.rig` scene): `hide_render`
    [F, N] of `hide`, the shape key values of the datablocks `keys` [F, K] each, `objects`' world matrices on the
    first frame, `slots` on the first frame."""
    out = {"hide_render": np.zeros((len(frames), 0), bool), "shape_keys": {}, "objects": None, "slots": None}
    if hide or keys:
        s = sc.sampler(hide_render=list(hide), shape_keys=list(keys))
        got = s.sample(np.asarray(frames, np.float64))
        out["hide_render"] = got.get("hide_render", out["hide_render"])
        out["shape_keys"] = got.get("shape_keys", {})
    if objects or slots:
        s = sc.sampler(objects=list(objects), slots=list(slots))
        got = s.sample(np.asarray(frames[:1], np.float64))
        out["objects"] = got.get("objects")
        out["slots"] = got.get("slots")
    return out

def _scene_records(S, brw):
    """lit.view (without its LUT), lit.film/render/eevee/world and workbench: from the scene file's settings
    (`settings.records`), else borrowed; with `world_groups` {name: group record} of the world's graph."""
    if "render" in S.doc["scene"]:
        from . import settings as ST
        rec = ST.records(S.doc)
        if _view_keyed(S):
            brw.take("(vi) view spans", "lit.view.spans ([[look.span]]: keyed view settings)")
            rec["view"]["spans"] = brw.doc["lit"]["view"]["spans"]
        return rec
    brw.take("(vi) scene-level records", "lit.view/film/render/eevee/world, workbench (no scene settings in the "
             "scene file)")
    L = brw.doc["lit"]
    return {"view": {k: v for k, v in L["view"].items() if k not in ("lut", "zero", "floor")}, "film": L["film"],
            "render": L["render"], "eevee": L["eevee"], "world": L["world"], "workbench": brw.doc["workbench"],
            "world_groups": {}}


def _view_keyed(S):
    """Whether the lights stage keyed the view settings ([[look.span]]: the view record's `spans`)."""
    sname = S.doc["scene"].get("name")
    return any(p.startswith("view_settings.") for p in S.anim_paths(("scenes", sname, None)))


def _lut_part(maker, settings, file):
    """The LUT part (kind "lut", `scn_ext_bake.lut`) of the view `settings` in the build's part cache, made by the
    part maker when it misses or is stale: (its file, its record {file, n, lo, hi, zero, floor})."""
    import hashlib
    name = hashlib.sha256(json.dumps([settings, file], sort_keys=True).encode()).hexdigest()[:16]
    folder = Path(NP.folder(maker.ctx.cache)) / f"lut_{name}"
    meta = None
    if (folder / "part.json").is_file():
        with open(folder / "part.json", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not NP.fresh(meta, settings, (), None, meta.get("clock"), meta.get("versions")):
            meta = None
    if meta is None:
        meta = maker.make("lut", name, "mkmmd.blender.scn_ext_bake:lut", (settings, file), table=settings,
                          folder=str(folder))
    return folder / meta["returns"]["file"], meta["returns"]


def _luts(S, view, maker, luts, brw, report):
    """The view's LUT and the looks' (the Standard view): ({bake file: source file}, view's {lut, zero, floor},
    looks.lut) from `luts` {"view" | "looks": part folder}, else the part maker's parts, else borrowed."""
    ds = (S.doc["scene"].get("display_settings") or {}).get("display_device", view["display"])
    want = {"view": ({"view_transform": view["transform"], "look": view["look"], "exposure": view["exposure"],
                      "gamma": view["gamma"], "display_device": view["display"]}, "view_lut.bin"),
            "looks": ({"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0,
                       "display_device": ds}, "looks_lut.bin")}
    files, recs = {}, {}
    for which, (settings, file) in want.items():
        if luts and which in luts:
            with open(Path(luts[which]) / "part.json", encoding="utf-8") as fh:
                rec = json.load(fh)["returns"]
            src = Path(luts[which]) / rec["file"]
        elif maker is not None and not (which == "view" and view["curve"]):
            src, rec = _lut_part(maker, settings, file)
        else:
            brw.take("(vi) LUTs", file)
            rec = brw.doc["lit"]["view"] if which == "view" else brw.doc["looks"]["lut"]
            rec = dict(rec["lut"], zero=rec["zero"], floor=rec["floor"]) if which == "view" else rec
            src = brw.folder / file
            files[file] = src
            recs[which] = rec
            continue
        report["native"].setdefault("LUT parts (vi)", []).append(which)
        files[file] = src
        recs[which] = rec
    v = recs["view"]
    view_lut = {"lut": {"file": "view_lut.bin", "n": v["n"], "lo": v["lo"], "hi": v["hi"]}, "zero": v["zero"],
                "floor": v["floor"]}
    lk = recs["looks"]
    looks = {"file": "looks_lut.bin", "n": lk["n"], "lo": lk["lo"], "hi": lk["hi"], "zero": lk["zero"],
             "floor": lk["floor"]}
    for s in view.get("spans") or []:                   # a span's LUT: borrowed with the spans
        files[s["lut"]["file"]] = brw.folder / s["lut"]["file"]
    return files, view_lut, looks



def _vertex_space(S, o, rest, world0):
    """bake.vertex_spaces without scene.glb: the glTF exporter writes a mesh deformed by an armature (find_armature)
    in the world on the export frame, any other in its own space; the bake calls it "local" when those bounds agree
    with the rest vertices' (an armature at identity), as it tests that first (`rest`: [V, 3] Blender axes, None
    for a mesh with no armature; `world0`: its 4x4 world matrix on frame0)."""
    if rest is None or S.find_armature(o) is None:
        return "local"
    W = np.asarray(world0, float)
    world = rest @ W[:3, :3].T + W[:3, 3]
    lo, hi = world.min(0), world.max(0)
    tol = 1e-3 + 1e-4 * float(np.abs(hi - lo).max())
    fits = np.allclose(rest.min(0), lo, atol=tol) and np.allclose(rest.max(0), hi, atol=tol)
    return "local" if fits else "world"


def _rest_positions(mesh_dir):
    """A mesh dump's `position` [V, 3] (mesh_dump's mesh.json / mesh.bin)."""
    with open(Path(mesh_dir) / "mesh.json", encoding="utf-8") as fh:
        m = json.load(fh)
    a = m["arrays"]["position"]
    return np.fromfile(Path(mesh_dir) / "mesh.bin", a["dtype"], int(np.prod(a["shape"])),
                       offset=a["offset"]).reshape(a["shape"]).astype(float)


# ================================================================================================= a stage's mesh (iii)
PROCEDURAL = ("TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_GRADIENT", "TEX_MAGIC", "TEX_BRICK", "TEX_CHECKER",
              "TEX_WHITE_NOISE", "TEX_MUSGRAVE", "TEX_GABOR")       # bake_lit.PROCEDURAL: an unlinked Vector
OBJECT_ATTRS = ("OBJECT", "INSTANCER", "VIEW_LAYER")
ATTR_COMP = {"FLOAT": 1, "INT": 1, "INT8": 1, "BOOLEAN": 1, "FLOAT2": 2, "INT32_2D": 2, "FLOAT_VECTOR": 3,
             "FLOAT_COLOR": 4, "BYTE_COLOR": 4, "QUATERNION": 4}


def _trees(docs, groups):
    """Every graph the material records `docs` reach, their node groups followed (each once)."""
    out, seen, todo = [], set(), [d["tree"] for d in docs if d and d.get("tree")]
    while todo:
        t = todo.pop()
        out.append(t)
        for nd in t["nodes"]:
            g = nd.get("group")
            if nd["type"] == "GROUP" and g and g not in seen and g in groups and groups[g].get("tree"):
                seen.add(g)
                todo.append(groups[g]["tree"])
    return out


def _reads(docs, groups):
    """bake_lit._reads on graph records: the attribute keys ("generated", "uv:<map>", "color:<name>", "attr:<name>",
    "tangent:<map>"; an empty name the render-active one) the materials read off a mesh."""
    out = set()
    for t in _trees(docs, groups):
        into = {(ln[2], ln[3]) for ln in t["links"]}
        outof = {(ln[0], ln[1]) for ln in t["links"]}
        for nd in t["nodes"]:
            ty, p, nm = nd["type"], nd["props"], nd["name"]
            vec = next((s for s in nd["inputs"] if s["name"] == "Vector"), None) \
                if ty in IMAGE_NODES + PROCEDURAL else None
            free = vec is not None and (nm, vec["identifier"]) not in into
            if ty == "TEX_IMAGE" and free:
                out.add("uv:")
            elif ty in PROCEDURAL and free:
                out.add("generated")
            elif ty == "TEX_COORD":
                for s in nd["outputs"]:
                    if s["name"] in ("UV", "Generated") and (nm, s["identifier"]) in outof:
                        out.add("uv:" if s["name"] == "UV" else "generated")
            elif ty == "UVMAP":
                out.add("uv:" + p.get("uv_map", ""))
            elif ty == "ATTRIBUTE" and p.get("attribute_type") == "GEOMETRY":
                out.add("attr:" + p.get("attribute_name", ""))
            elif ty == "VERTEX_COLOR":
                out.add("color:" + p.get("layer_name", ""))
            elif ty == "NORMAL_MAP" and p.get("space") == "TANGENT":
                out.add("tangent:" + p.get("uv_map", ""))
            elif ty == "TANGENT":
                out.add("tangent:" + p.get("uv_map", "") if p.get("direction_type") == "UV_MAP" else "generated")
            elif ty == "NEW_GEOMETRY" and any(s["name"] == "Tangent" and (nm, s["identifier"]) in outof
                                               for s in nd["outputs"]):
                out.add("generated")
    return out


def _object_reads(docs, groups):
    """bake_lit._object_reads on graph records: the sorted "KIND:name" keys of Attribute nodes read per object."""
    return sorted({f"{nd['props']['attribute_type']}:{nd['props'].get('attribute_name', '')}"
                   for t in _trees(docs, groups) for nd in t["nodes"]
                   if nd["type"] == "ATTRIBUTE" and nd["props"].get("attribute_type") in OBJECT_ATTRS})


class _Dump:
    """A mesh dump (mesh_dump.py format 2: Blender's, or the native hand-over's) memory-mapped."""

    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / "mesh.json", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        p = self.folder / "mesh.bin"
        self.raw = np.memmap(p, np.uint8, "r") if p.stat().st_size else np.zeros(0, np.uint8)
        self.attrs = {a["name"]: a for a in self.meta.get("attributes") or []}

    def __getitem__(self, k):
        a = self.meta["arrays"][k]
        n = int(np.prod(a["shape"]))
        return np.frombuffer(self.raw, a["dtype"], n, a["offset"]).reshape(a["shape"]) if n else \
            np.zeros(a["shape"], a["dtype"])

    def has(self, k):
        return k in self.meta["arrays"]

    def attr(self, name):
        """(domain, values [n, comp] float32) of an attribute, or None."""
        a = self.attrs.get(name)
        if a is None or a["data_type"] not in ATTR_COMP:
            return None
        return a["domain"], self[a["array"]].reshape(-1, ATTR_COMP[a["data_type"]]).astype(np.float32)


def _split(cv, cols, ints=()):
    """bake_lit._split: corners of one vertex with the same data are one vertex: (each vertex's first corner, each
    corner's vertex), vertices in the order of the mesh's, then of their first corner."""
    parts = [cv.astype(np.uint32)[:, None]] + [np.asarray(i).astype(np.uint32).reshape(len(cv), -1) for i in ints]
    for c in cols:
        c = np.ascontiguousarray(c, np.float32).reshape(len(cv), -1) + np.float32(0.0)     # -0.0 is 0.0
        parts.append(c.view(np.uint32))
    m = np.ascontiguousarray(np.concatenate(parts, 1))
    key = m.view(np.dtype((np.void, 4 * m.shape[1]))).ravel()
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    order = np.lexsort((first, cv[first]))
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return first[order], rank[inv.ravel()]


def _geom(d, reads, nslots, base=None, bends=False):
    """bake_lit._geom of a mesh dump `d` (`_Dump`) in its own space: {src, corner, first, attrs {position, normal,
    generated}, named {source: per-vertex array}, alias {key: source}, tris, slots}, or None (nothing to draw).
    `reads`: the attribute keys its materials read (`_reads`); `base`: the positions per mesh vertex (the reference
    shape key's); `bends`: it deforms, so its corner fans split vertices too (bake_lit: `fans`)."""
    m = d.meta
    if not m["corners"] or not m["faces"]:
        return None
    co = d["position"]
    cv = d["corner_vert"].astype(np.int32)
    fo = d["face_offsets"].astype(np.int32)
    start, tot = fo[:-1], np.diff(fo).astype(np.int32)
    cpoly = np.repeat(np.arange(len(tot), dtype=np.int32), tot)
    cn = d["corner_normal"]
    uvs = list(m.get("uv_maps") or [])
    act_uv = m.get("uv_active_render") or (uvs[0] if uvs else None)
    data, alias = {}, {}
    for key in sorted(reads):
        kind, _, name = key.partition(":")
        if kind == "tangent" and (name or act_uv) in uvs:
            raise AssembleError(f"mesh {m['object']!r}: tangents (MikkTSpace) of a stage's mesh are not native yet")
        src = (name or act_uv) if kind == "uv" else (name or m.get("color_default")) if kind == "color" else \
            name if kind == "attr" and name and not name.startswith(".") else None
        if src is None or (kind == "uv" and src not in uvs):
            continue
        if src not in data:
            a = d.attr(src)
            if a is None or a[0] not in ("POINT", "CORNER", "FACE"):
                continue
            data[src] = a[1][cv] if a[0] == "POINT" else a[1][cpoly] if a[0] == "FACE" else a[1]
        alias[key] = src
    srcs = sorted(data)
    cols = [data[s] for s in srcs]
    dom = m.get("normals_domain", "CORNER")
    ints = [cpoly] if dom == "FACE" else []
    if bends:
        from ..core import bend as BD
        sharp = d.attr("sharp_edge")
        sharp = sharp[1][:, 0] != 0 if sharp is not None else np.zeros(m["edges"], bool)
        flat = d.attr("sharp_face")
        smooth = flat[1][:, 0] == 0 if flat is not None else np.ones(m["faces"], bool)
        ints.append(BD.fans(cv, cpoly, d["corner_edge"].astype(np.int64), start, tot, sharp, smooth)[0])
    first, corner = _split(cv, cols if dom != "CORNER" else [cn] + cols, ints)
    src = cv[first]
    tl = d["tri_corners"].astype(np.int32)
    mi = d.attr("material_index")
    mi = mi[1][:, 0].astype(np.int32)[d["tri_face"]] if mi is not None else np.zeros(len(tl), np.int32)
    mi = np.clip(mi, 0, max(nslots - 1, 0))
    order = np.argsort(mi, kind="stable")
    slot, at, count = np.unique(mi[order], return_index=True, return_counts=True)
    pos = (co if base is None else base)[src].astype(float)
    nor = cn[first].astype(float)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
    if "texspace_location" in m:                       # Blender's (auto or set)
        loc, size = np.array(m["texspace_location"]), np.array(m["texspace_size"])
    else:                                              # auto: the vertices' bounds, in float32 as Blender's
        lo, hi, h = co.min(0), co.max(0), np.float32(0.5)
        loc, size = ((lo + hi) * h).astype(float), ((hi - lo) * h).astype(float)
    size = np.where(np.abs(size) > 0.0, size, 1.0)
    attrs = {"position": (pos @ AXES3.T).astype(np.float32), "normal": (nor @ AXES3.T).astype(np.float32),
             "generated": (((co[src] - loc) / size) * 0.5 + 0.5).astype(np.float32)}
    return {"src": src, "corner": corner, "first": first, "attrs": attrs,
            "named": {s: data[s][first] for s in srcs}, "alias": alias,
            "tris": corner[tl[order]].astype(np.uint32), "tri_loops": tl[order],
            "slots": [[int(s), int(a), int(c)] for s, a, c in zip(slot, at, count)]}


def _dump_morphs(d, blocks, groups):
    """bake_lit._morphs of a dump: (key block indices, deltas [k, V, 3] per mesh vertex, Blender axes) of the relative
    keys that can move it; `blocks`: the scene file's key blocks (relative_key, mute, vertex_group)."""
    P = d["shape_key_position"].astype(float)
    names = [b["name"] for b in blocks]
    idx, deltas = [], []
    for i, b in enumerate(blocks):
        if i == 0 or b.get("mute") or b.get("relative_key", names[0]) == b["name"]:
            continue
        dl = P[i] - P[names.index(b.get("relative_key") or names[0])]
        if b.get("vertex_group"):
            w = np.zeros(len(P[i]))
            if b["vertex_group"] in groups and d.has("deform_offsets"):
                gi = groups.index(b["vertex_group"])
                off = d["deform_offsets"].astype(np.int64)
                vi = np.repeat(np.arange(len(off) - 1), np.diff(off))
                sel = d["deform_group"] == gi
                w[vi[sel]] = d["deform_weight"][sel]
            dl = dl * w[:, None]
        idx.append(i)
        deltas.append(dl)
    return idx, (np.array(deltas) if deltas else np.zeros((0, len(P[0]) if len(P) else 0, 3)))


def _put_geom(blob, g):
    """bake_lit._write_geom into a `_Blob`: (attributes {key: spec}, triangles spec)."""
    def put(a):
        return {"offset": blob.put(a, "f32"), "comp": int(a.shape[1]), "type": "f32"}
    attrs = {k: put(a) for k, a in g["attrs"].items()}
    named = {s: put(a) for s, a in g["named"].items()}
    attrs.update({k: named[s] for k, s in g["alias"].items()})
    return attrs, {"offset": blob.put(g["tris"], "u32"), "count": int(len(g["tris"]))}


# ================================================================================================= the bend fit (v)
def _rig_bin(rig_bin):
    """`mkr-rig`: the given one, else beside the library `mkmmd.native.rig` loads."""
    if rig_bin is None:
        from . import rig
        rig_bin = rig.library_path().parent / "mkr-rig"
    return Path(rig_bin)


def _bend_frames(n):
    """bake_lit.Lit's frames (clip indices): the self-check's (first, middle, last) and the fit's 8 others."""
    check = sorted({0, n // 2, n - 1})
    return check, sorted({int(round(x)) for x in np.linspace(0, n - 1, 10)[1:-1]} - set(check))


class _BendFits:
    """`mkr-rig bend` (notes: bendfit_doc) over `want` [(object, mesh dump, part key or None)], started here and
    running beside what follows (the walk): `fits()` waits for it, {object: its fit {fans, check, arrays...} or
    {error}}; `check`, `fit`: the check and fit frames. A fit or check frame inside a freeze reads the held world's
    frame (`freezes`: bake.json's), as Blender's bake captures them in its loop."""

    def __init__(self, rig_bin, scene_dir, frame0, n, freezes, want, store, work):
        from ..core import freeze as FZ
        self.check, self.fit = _bend_frames(n)
        self.names = {nm for nm, *_ in want}
        self.work, self.proc, self._fits = work, None, {} if not want else None
        if not want:
            return
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        store.mkdir(parents=True, exist_ok=True)
        job = {"fit_frames": [FZ.source(freezes, frame0 + k) for k in self.fit],
               "check_frames": [FZ.source(freezes, frame0 + k) for k in self.check], "store": str(store),
               "meshes": [{"name": nm, "mesh": str(Path(d).resolve()), "key": key} for nm, d, key in want]}
        with open(work / "job.json", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(job, ensure_ascii=False))
        self.log = open(work / "log.txt", "w+", encoding="utf-8")
        self.proc = subprocess.Popen([str(rig_bin), "bend", str(scene_dir), str(work / "job.json"), str(work / "out")],
                                     stdout=self.log, stderr=subprocess.STDOUT, text=True)

    def fits(self):
        if self._fits is not None:
            return self._fits
        work = self.work
        code = self.proc.wait()
        self.log.seek(0)
        said = self.log.read().strip()
        self.log.close()
        if code not in (0, 1) or not (work / "out" / "bend.json").is_file():
            raise AssembleError(f"mkr-rig bend failed: {said}")
        with open(work / "out" / "bend.json", encoding="utf-8") as fh:
            doc = json.load(fh)
        raw = np.fromfile(work / "out" / "bend.bin", np.uint8)
        out = {}
        for m in doc["meshes"]:
            if "error" not in m:
                for k, a in m["arrays"].items():
                    m[k] = np.frombuffer(raw, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"])
            out[m["name"]] = m
        shutil.rmtree(work, ignore_errors=True)
        self._fits = out
        return out


def _bend_tables(f, src, corner, tri_loops, d):
    """A fit in the mesh's own indexing (`f`: vertex, ref, other per fan; edge_fan, edge_far per fan edge; fan,
    alpha, beta per corner) composed with the bake's vertices (`src`, `corner`, `tri_loops`) as
    bake_lit.Lit._capture_track does: what `_put_bend` writes."""
    cv = d["corner_vert"].astype(np.int64)
    fo = d["face_offsets"].astype(np.int64)
    start, tot = fo[:-1], np.diff(fo)
    cpoly = np.repeat(np.arange(len(tot)), tot)
    at = np.arange(len(cv)) - start[cpoly]
    cnext = start[cpoly] + (at + 1) % tot[cpoly]
    cprev = start[cpoly] + (at - 1) % tot[cpoly]
    nface, nv = len(tot), int(d.meta["vertices"])
    fan, nfan, ns = np.asarray(f["fan"], np.int64), len(f["vertex"]), len(src)
    anyv = np.zeros(nv, np.int64)
    anyv[src] = np.arange(ns)
    per = np.zeros((ns, 3))
    per[corner] = np.stack([fan, f["alpha"], f["beta"]], 1)
    tri_face = cpoly[tri_loops[:, 0]]

    def csr(keys, k):
        return np.r_[0, np.cumsum(np.bincount(keys, minlength=k))]
    tables = {"corners": (csr(fan, nfan), np.stack([cpoly, anyv[cv[cprev]], anyv[cv[cnext]]],
                                                   1)[np.argsort(fan, kind="stable")].ravel()),
              "edges": (csr(np.asarray(f["edge_fan"], np.int64), nfan), anyv[np.asarray(f["edge_far"], np.int64)]),
              "faces": (csr(tri_face, nface), np.argsort(tri_face, kind="stable"))}
    return {"fan": per[:, 0].astype(np.int64), "bend": per[:, 1:], "fans": nfan,
            **{k: anyv[np.asarray(f[v], np.int64)] for k, v in (("center", "vertex"), ("ref", "ref"), ("other", "other"))},
            "tables": tables}


def _put_bend(blob, t, attrs):
    """A fit composed (`_bend_tables`) written as Lit.finish writes it: attributes `fan`, `bend` into `attrs`; the
    bend record."""
    attrs["fan"] = {"offset": blob.put(t["fan"], "u32"), "comp": 1, "type": "u32"}
    attrs["bend"] = {"offset": blob.put(t["bend"], "f32"), "comp": 2, "type": "f32"}
    rec = {"fans": t["fans"], **{k: blob.put(t[k], "u32") for k in ("center", "ref", "other")}}
    for k, (offs, items) in t["tables"].items():
        rec[k] = {"count": len(offs) - 1, "offsets": blob.put(offs, "u32"), "items": blob.put(items, "u32"),
                  "size": len(items)}
    return rec


# ================================================================================================= the assembler
def assemble(scene_dir, parts, out_dir, *, project, borrow=None, maker=None, luts=None, base=None, maps=None,
             handed=None, meshes=None, rig_bin=None, bend=True, bend_store=None, remap=(), rows=True, clip=False,
             log=None, doc=None, rig_scene=None):
    """Write the bake folder `out_dir` (module docstring). `parts`: part folders in the build's order; `base`: the scene
    file the parts were merged into (the scene stage's), for their names; `maps`: instead, each part's names in the
    scene ({kind: {part name: scene name}}, what `parts.merge` answered when the build merged it); `project`: a
    `mkmmd.project.Project` (or its folder): the clip, outputs and the cut's tables; `borrow`: a bake of the same
    scene by Blender, for what is not native yet (BORROWED; None: a bake that needs one is an AssembleError naming
    it); `maker`: the build's part maker (`mkmmd.native.partmaker.Maker`, Drive's `ctx.part_maker`), which makes the
    view LUTs as parts of kind "lut" when the cache misses them; `luts`: instead, {"view" | "looks": LUT part folder}
    (neither: the LUTs are borrowed); `handed`: {"meshes": [...], "materials": [...]} the stages made or changed
    after the parts (kind iii, taken from `borrow`; default: what `stage_work` finds); `meshes`: {object: mesh dump
    folder} of the meshes stages made (a by-frame mesh's base mesh); `rig_bin`: `mkr-rig` built with `bakerows`
    (default: beside the library `mkmmd.native.rig` loads); `remap`: [(old, new)] prefixes of a mesh cache's path;
    `rows`: run `mkr-rig bake` (else only the static folder `<out_dir>.static` is written); `clip`: with it, the clip
    stage's search (`mkr-rig bake --clip`: `clip.json` and `clip.reach.npz` beside `out_dir`, report["clip"]).
    Returns the report (`borrowed`: {kind: [what]} taken from `borrow`)."""
    # `doc`: the scene file's scene.json as the build holds it (else read from `scene_dir`); `rig_scene`: an open
    # `mkmmd.native.rig` scene of the same state (else opened on `scene_dir`): what the build has in memory.
    from ..project import Project
    t_all = time.perf_counter()
    times = {}
    say = log or (lambda *a: None)
    proj = project if isinstance(project, Project) else Project.load(project)
    out_dir = Path(out_dir)
    t = time.perf_counter()
    S = _Scene(scene_dir, doc)
    times["scene"] = time.perf_counter() - t

    # ---------------------------------------------------------------- the parts, under the scene's names (ii)
    t = time.perf_counter()
    if maps is None:
        _, maps, _, _ = NP.merge_all(base if base is not None else NP.empty(), [(p, None, None) for p in parts])
    caps = [_Part(p, m) for p, m in zip(parts, maps)]
    cap_mesh, mat_src, group_src, image_src, mesh_dirs, cap_obj = {}, {}, {}, {}, {}, {}
    eval_dirs, eval_slots = {}, {}                      # evaluated meshes (a NODES modifier applied) for the walk
    shadow_default = []
    for c in caps:
        cap_mesh.update({n: (c, r) for n, r in c.meshes.items()})
        cap_obj.update(c.objects_rec)
        for k, v in c.materials.items():                # a material shared by name: the later builder's values win
            mat_src[k] = (c, v)
        for k, v in c.groups.items():
            group_src.setdefault(k, (c, v))
        for k, v in c.images.items():
            image_src.setdefault(k, (c, v))
        mesh_dirs.update(c.mesh_dirs)
        eval_dirs.update(c.eval_dirs)
        eval_slots.update(c.eval_slots)
    mesh_dirs.update({k: Path(v) for k, v in (meshes or {}).items()})
    missing = sorted(n for c in caps for n in c.objects if n not in S.objects)
    times["parts"] = time.perf_counter() - t

    hand = Path(scene_dir) / "handover"                 # what the stages made or changed, from the native model
    hand_dumps, hand_mats = {}, {}
    if (hand / "handover.json").is_file():
        with open(hand / "handover.json", encoding="utf-8") as fh:
            ho = json.load(fh)
        with open(hand / "materials.json", encoding="utf-8") as fh:
            hand_mats = json.load(fh)
        hand_dumps = {nm: hand / "meshes" / nm for nm in ho["meshes"] if (hand / "meshes" / nm / "mesh.json").is_file()}
        mesh_dirs.update(hand_dumps)
        for k, v in hand_mats.items():                  # a record may carry images no part holds (breathe's films)
            v = dict(v, anim=[])
            for n, r in (v.pop("images", None) or {}).items():
                image_src.setdefault(n, (None, r))
            mat_src[k] = (None, v)
        if handed is None:
            handed = {"meshes": list(ho["meshes"]), "materials": list(ho["materials"])}
    handed = handed if handed is not None else stage_work(S, caps)
    report = {"borrowed": {}, "native": {}, "notes": [], "missing_objects": missing, "handed": handed}
    brw = _Borrow(borrow, report)
    B = brw.doc
    b_lit = {m["name"]: m for m in B["lit"]["meshes"]}

    # ---------------------------------------------------------------- the clip
    fps, frame0 = proj.fps, proj.frame0
    n = int(round(proj.duration * fps))
    frames = np.arange(frame0, frame0 + n, dtype=np.float64)
    outputs = [{"name": o.name, "size": list(o.size)} for o in proj.outputs]
    if not outputs:                       # bake.py: the render's resolution (the scene file's render settings)
        rs = S.doc["scene"].get("render")
        if rs is None:
            raise AssembleError("the project has no [[output]] and the scene file no render settings (its "
                                "resolution)")
        outputs = [{"name": "main", "size": [int(rs["resolution_x"]), int(rs["resolution_y"])]}]
    shots = S.scene_json("mk_shots", "[]")
    cut = {o["name"]: [{"shot": e["name"], "from": round((e["from"] - frame0) / fps, 4),
                        "to": round((e["to"] - frame0) / fps, 4), "camera": e["cameras"].get(o["name"])}
                       for e in sorted((e for e in shots if not e.get("plate")), key=lambda e: e["from"])
                       if e["cameras"].get(o["name"])] for o in outputs}
    cams = sorted({c for e in shots for c in (e.get("cameras") or {}).values() if c in S.objects})
    freezes = S.scene_json("mk_freeze", "[]")

    # ---------------------------------------------------------------- what draws, and how
    ob = S.objects
    scene_objs = [ob[nm] for nm in S.order]
    looks = [o for o in scene_objs if o["type"] in FLAT_TYPES and S.renders(o)]
    how = {o["name"]: _baked(S, o) for o in looks}
    blocks = []
    for o in scene_objs:
        if not S.renders(o):
            continue
        p = o["props"]
        if o["type"] == "EMPTY" and p.get("instance_type") == "COLLECTION" and p.get("instance_collection"):
            blocks.append((o, f"instances collection {p['instance_collection']['name']!r}"))
        elif p.get("instance_type") in ("VERTS", "FACES") and any(x.get("parent") == o["name"] for x in scene_objs):
            blocks.append((o, "instances its children"))
        elif o["type"] in ("VOLUME", "GPENCIL", "GREASEPENCIL"):
            blocks.append((o, f"a {o['type'].lower()} object"))
    flex = [o for o in looks if how[o["name"]][0] == "by_frame"]
    meshes = [o for o in scene_objs if o["type"] == "MESH" and not S.is_type(o)
              and (o["name"] not in how or how[o["name"]][0] == "glb")]
    enabled = S.enabled()
    watch = [o for o in scene_objs if o["name"] in enabled and "mk_screen" not in (o.get("custom") or {})
             and (S.renders(o) or "mk_aspect" in (o.get("custom") or {}))]
    screen_objs = [o for o in scene_objs if "mk_screen" in (o.get("custom") or {})]
    always = {o["name"]: "mk_aspect" in (o.get("custom") or {}) and not S.keyed_hide(o["name"]) for o in watch}
    lights, tracks, lflex, left = [], [], [], {}
    for o in watch:
        if o["type"] == "LIGHT":
            lights.append(o)
            continue
        if o["type"] in UNDRAWN:
            left[o["name"]] = (UNDRAWN[o["type"]], o["name"])
            continue
        p = o["props"]
        if p.get("instance_type") == "COLLECTION" and p.get("instance_collection"):   # a geometry-nodes object is a
            raise AssembleError(f"object {o['name']!r}: instances are not implemented natively")  # by-frame mesh
        if o["type"] == "MESH":
            kind, arm, why = _kind(S, o)
        elif o["type"] in EVALUATED:
            kind, arm, why = "by_frame", None, f"a {o['type'].lower()} object"
        else:
            continue
        (lflex if kind == "by_frame" else tracks).append((o, kind, arm, why))

    # ---------------------------------------------------------------- the evaluator: visibility, keys, frame0
    t = time.perf_counter()
    hide_names = sorted({o["name"] for o in looks} | {o["name"] for o in watch} | {o["name"] for o in meshes}
                        | {b["name"] for b, _ in blocks})
    sk_names = sorted({S.shape_keys_of(o)["name"] for o, *_ in tracks if S.shape_keys_of(o)})
    gcand = {**B["lit"]["groups"], **{k: v for k, (c, v) in group_src.items()}}
    sett = _scene_records(S, brw)
    world = sett["world"]
    if world is not None and world.get("anim"):
        raise AssembleError("the borrowed world's animated node values (lit.world.anim) are not implemented natively")
    wchans = _channels(S, "worlds", world["name"], world) if world is not None and world.get("tree") else []
    gchans = [(g, *ch) for g, d in gcand.items() if d.get("tree") for ch in _channels(S, "node_groups", g, d)]
    chans = []                     # (material, node, socket record, io, path) of every keyed or driven socket
    cand = {**B["lit"]["materials"], **{k: d for k, (c, d) in mat_src.items()}}
    for m, d in cand.items():
        for node, s, io, path in _channels(S, "materials", m, d):
            chans.append((m, node, s, io, path))
    slots, slot_at = [], {}            # what the evaluator samples on frame0; (owner, path) -> [(index, slot)]

    def add_slots(kind, owner, path, s, embedded):
        """The socket's keyed or driven components (another keeps its stored value)."""
        owners = [(kind, owner, None)] + ([(kind, owner, "node_tree")] if embedded else [])
        keyed = S.anim_keys(*owners)
        emb = "node_tree" if embedded and path in S.anim_paths((kind, owner, "node_tree")) else None
        for i in range(len(s["value"]) if isinstance(s["value"], list) else 1):
            if (path, i) in keyed:
                slot_at.setdefault((owner, path), []).append((i, len(slots)))
                slots.append((kind, owner, path, i) + ((emb,) if emb else ()))
    for m, node, s, io, path in chans:
        add_slots("materials", m, path, s, True)
    for node, s, io, path in wchans:
        add_slots("worlds", world["name"], path, s, True)
    for g, node, s, io, path in gchans:                 # a shader node group's (lit.groups[].anim)
        add_slots("node_groups", g, path, s, False)
    from . import rig
    rsc = rig_scene if rig_scene is not None else rig.open(scene_dir)
    if rows:                        # which records exist comes from mkr-rig bake's walk (members.json): candidates now
        vals = _values(rsc, S, frames, [], [], [o["name"] for o in meshes], slots)
        shows = {nm: np.ones(n, bool) for nm in hide_names}
        live_blocks = None
    else:                           # no walk: the evaluator's pass over the clip
        vals = _values(rsc, S, frames, hide_names, sk_names, [o["name"] for o in meshes], slots)
        hpos = {nm: i for i, nm in enumerate(hide_names)}
        shows = {nm: ~vals["hide_render"][:, hpos[nm]] for nm in hide_names}
        live_blocks = {k: set(np.flatnonzero((v != 0.0).any(0)).tolist()) for k, v in vals["shape_keys"].items()}

    def is_live(key, i):
        """Whether block `i` of the shape-key datablock `key` moves its mesh on some frame (None: a candidate)."""
        return live_blocks is None or i in live_blocks.get(key, ())
    world0 = {o["name"]: vals["objects"][0, i] for i, o in enumerate(meshes)} if meshes else {}
    times["evaluator"] = time.perf_counter() - t

    # ---------------------------------------------------------------- placeholders: bake.bin's order (Blender's)
    seq = iter(range(1, 1 << 40))

    def at():
        return next(seq)

    # ---------------------------------------------------------------- glb meshes, armatures, cameras, by-frame
    t = time.perf_counter()
    # bake.export_glb: the exporter sees no object disabled in viewports (hide_viewport, as the scene file holds it:
    # saved on frame0, the export frame); such a mesh is "not exported" (bed_b's dragonfly wings, keyed to show later)
    keep = [o for o in meshes if shows[o["name"]].any() and not o["props"].get("hide_viewport")]
    spaces = {}
    for o in keep:
        nm = o["name"]
        if nm not in mesh_dirs and nm not in handed["meshes"]:
            if rows:                # a candidate: the walk says whether it shows; with no mesh it cannot be a record
                report["notes"].append(f"mesh {nm!r}: in no part and no hand-over: left out of the candidates")
                continue
            raise AssembleError(f"mesh {nm!r}: no part holds its mesh and no stage hands it over")
        rest = None
        if S.find_armature(o) is not None:
            if nm not in mesh_dirs:
                raise AssembleError(f"mesh {nm!r}: deformed by an armature, and no mesh dump of it (meshes=)")
            rest = _rest_positions(mesh_dirs[nm])
        spaces[nm] = _vertex_space(S, o, rest, world0[nm])
    times["spaces"] = time.perf_counter() - t
    lit_arms = {arm for o, kind, arm, _ in tracks if kind == "skinned" and (always[o["name"]] or shows[o["name"]].any())}
    used_arms = sorted({S.find_armature(o) for o in keep if S.find_armature(o)} | lit_arms)
    armatures = []
    for a in used_arms:
        armatures.append({"name": a, "bones": [pb["name"] for pb in ob[a]["pose"]["bones"]], "offset": at()})
    nodes, morphs = [], []
    for o in keep:
        nm = o["name"]
        if nm not in spaces:
            continue
        nodes.append({"name": nm, "vertices": spaces[nm], "frames": n, "offset": at(),
                      "armature": S.find_armature(o)})
        sk = S.shape_keys_of(o)
        if sk and len(sk["blocks"]) > 1:
            morphs.append({"name": nm, "count": len(sk["blocks"]) - 1, "offset": at()})
    cameras = []
    from ..core import fisheye as FE
    for c in cams:
        cd = S.cameras[ob[c]["data"]]["props"]
        rec = {"name": c, "sensor": float(cd["sensor_width"]), "sensor_height": float(cd["sensor_height"]),
               "fit": cd["sensor_fit"], "offset": at(), "clip_at": at()}
        fish = FE.params(cd)
        if fish is not None:
            rec["fisheye"] = {"projection": fish[0], "lens": fish[1], "field": fish[2]}
        cameras.append(rec)

    b_slots = {e["name"]: e["materials"] for e in B["lit"]["meshes"]}
    b_slots.update({e["name"]: e["materials"] for e in B["by_frame"]})

    def slots_of(o, evaluated=True):
        """An object's material slots: a stage's own object's as the stage hands them over (the borrowed bake's for
        now); an evaluated mesh's (`evaluated`: what its nodes set); the part's capture (meshes); else the active
        material (a curve: the capture holds no slots of objects but meshes yet)."""
        if o["name"] in hand_dumps:
            return list(_Dump(hand_dumps[o["name"]]).meta.get("materials") or []) or [None]
        if o["name"] in handed["meshes"] and o["name"] in b_slots:
            brw.take("(iii) material slots", o["name"])
            return list(b_slots[o["name"]])
        if evaluated and o["name"] in eval_slots:        # its nodes set the slots: the evaluated mesh's
            return list(eval_slots[o["name"]]) or [None]
        if o["name"] in cap_obj:                         # the capture's every object (parts made since 2026-12-04)
            return list(cap_obj[o["name"]]["materials"]) or [None]
        if o["name"] in cap_mesh:
            return list(cap_mesh[o["name"]][1]["materials"])
        me = S.meshes.get(o["data"]) if o["type"] == "MESH" else None
        if me is not None and me.get("materials"):       # a stage's mesh in no part: its data's (slots link DATA)
            return list(me["materials"])
        am = o["props"].get("active_material")
        return [am["name"]] if am else [None]

    def shadow_of(o):
        """display.show_shadows: the capture's (parts made since 2026-12-04), else Blender's default."""
        rec = cap_obj.get(o["name"])
        if rec is None or "shadow" not in rec:
            shadow_default.append(o["name"])
            return True
        return bool(rec["shadow"])

    by_frame = []
    for o in flex:
        if shows[o["name"]].any():
            by_frame.append({"name": o["name"], "materials": slots_of(o), "geoms": [], "frames": [-1] * n})

    # ---------------------------------------------------------------- the lit meshes
    blob_dir = out_dir.with_name(out_dir.name + ".static")
    shutil.rmtree(blob_dir, ignore_errors=True)
    blob_dir.mkdir(parents=True)
    blob = _NullBlob() if rows else _Blob(blob_dir / "lit.bin")    # with the walk: lit.bin is written after it
    if rows:
        open(blob_dir / "lit.bin", "wb").close()
    lit_meshes, lit_mats = [], []

    def add_mats(names):
        for m in names:
            if m is not None and m not in lit_mats:
                lit_mats.append(m)
    screen_recs, screen_left, screen_bytes = [], [], b""
    if screen_objs:                 # screen type (ScreenType's words): its arrays first in lit.bin, in both passes
        from . import screentype as ST
        mem = _Blob()
        try:
            screen_recs, screen_left = ST.words(rsc, S, list(zip(parts, maps)), frame0, n, mem.put)
        except ST.ScreenTypeError as e:
            raise AssembleError(str(e)) from None
        pos = {nm: i for i, nm in enumerate(S.order)}
        screen_recs.sort(key=lambda r: pos[r["name"]])     # bake_lit's: the scene's order
        for r in screen_recs:                           # bake_lit._geom: the slots that hold triangles, renumbered
            used = sorted({s[0] for g in r["by_frame"]["geoms"] for s in g["slots"]})
            new = {i: j for j, i in enumerate(used)}
            for g in r["by_frame"]["geoms"]:
                g["slots"] = [[new[s[0]], *s[1:]] for s in g["slots"]]
            r["materials"] = [r["materials"][i] for i in used]
        screen_bytes = mem.fh.getvalue()
        blob.put_bytes(screen_bytes)                    # at 0: the offsets the words hold
        for r in screen_recs:
            add_mats(r["materials"])
        report["native"]["screen type"] = [r["name"] for r in screen_recs]
    shown_tracks = [(o, kind, arm, why) for o, kind, arm, why in tracks if always[o["name"]] or shows[o["name"]].any()]
    bf = None
    if bend:                                            # the bend fit (v): `mkr-rig bend` over every bending mesh,
        tb = time.perf_counter()                        # beside the walk: its tables are written after it
        want = [(o["name"], mesh_dirs[o["name"]], (cap_mesh[o["name"]][0].meta.get("key")
                                                    if o["name"] in cap_mesh and o["name"] not in hand_dumps else None))
                for o, kind, *_ in shown_tracks if (kind == "skinned" or S.shape_keys_of(o) is not None)
                and o["name"] in mesh_dirs and (o["name"] in hand_dumps or o["name"] not in handed["meshes"])]
        store = Path(bend_store) if bend_store is not None else out_dir.with_name(out_dir.name + ".bendfit")
        bf = _BendFits(_rig_bin(rig_bin), scene_dir, frame0, n, freezes, want, store,
                       out_dir.with_name(out_dir.name + ".bend"))
        times["bend fit"] = time.perf_counter() - tb    # its start; the wait for it is added where it is taken

    def fits():
        """The bend fit's {object: fit or {error}}, waited for the first time."""
        if bf is None:
            return {}
        if "bend" not in report:
            tb = time.perf_counter()
            got = bf.fits()
            times["bend fit"] += time.perf_counter() - tb
            report["bend"] = {nm: {k: f.get(k) for k in ("reused", "seconds", "error") if k in f}
                              for nm, f in got.items()}
        return bf.fits()

    def check_meshes():
        return {nm: {"normal_deg": f["check"]["normal_deg"]} for nm, f in fits().items()
                if "error" not in f and f.get("check")}

    bend_maps, bend_done = {}, {}   # a candidate's maps (before the walk); its fit composed (beside the walk)

    def bend_of(nm, nv, attrs, maps):
        """The mesh's bend record (writing its arrays): the native fit's (`maps()`: the bake's src, corner and
        tri_loops and the mesh dump), else the borrowed bake's. A candidate before the walk composes none: a mesh
        the fit was asked for is taken as fitted (a failed fit is borrowed or refused after the walk); its maps are
        kept for `compose_bends`."""
        if isinstance(blob, _NullBlob) and bf is not None and nm in bf.names:
            report["native"].setdefault("bend fit (v)", []).append(nm)
            bend_maps[nm] = maps
            return None
        f = fits().get(nm) if bf is not None and nm in bf.names else None
        if f is not None and "error" not in f:
            report["native"].setdefault("bend fit (v)", []).append(nm)
            t = bend_done.pop(nm, None)
            return _put_bend(blob, _bend_tables(f, *maps()) if t is None else t, attrs)
        brw.take("(v) bend fit", nm + (f": {f['error']}" if f else ""))
        if nm not in b_lit or b_lit[nm].get("bend") is None or b_lit[nm]["vertices"] != nv:
            raise AssembleError(f"lit mesh {nm!r}: no bend fit to borrow")
        return _copy_bend(blob, brw.mm, b_lit[nm], nv, attrs)
    for o, *_ in shown_tracks:
        add_mats(slots_of(o))
    flex_shown = [(o, why) for o, kind, arm, why in lflex if always[o["name"]] or shows[o["name"]].any()]
    wt_recs, wt_bytes = {}, b""
    wt_objs = [o for o, _ in flex_shown if S.is_type(o)]
    if wt_objs:                     # world type (worldtype.texts): a text's per-frame words, made here; the walk copies
        from . import worldtype as WT
        wmem = _Blob()
        def rd(mats):
            return _reads([d for d in (_doc_of(m, {}, mat_src, brw) for m in dict.fromkeys(mats) if m is not None) if d],
                          gcand)
        recs, wt_left = WT.texts(rsc, S, list(zip(parts, maps)), frame0, n, wmem.put, rd,
                                 WT.clip_extra(S, frame0, n) if clip else ())   # frames the clip search reaches
        if wt_left:
            raise AssembleError("; ".join(f"text {r['name']!r}: {r['why']}" for r in wt_left))
        wt_recs, wt_bytes = {r["name"]: r for r in recs}, wmem.fh.getvalue()
        wt_base = 0 if rows else blob.put_bytes(wt_bytes)
        for r in recs:
            for gm in r["by_frame"]["geoms"]:
                gm["triangles"]["offset"] += wt_base
                for a in gm["attributes"].values():
                    a["offset"] += wt_base
        if rows:
            with open(blob_dir / "lit.bin", "wb") as fh:    # the walk copies each record's part (Make::Copy)
                fh.write(wt_bytes)
        report["native"]["world type"] = {r["name"]: r["stats"] for r in recs}
        eval_slots.update({nm: list(r["materials"]) for nm, r in wt_recs.items()})    # what its Set Material gives
    for o, _ in flex_shown:
        add_mats(slots_of(o))
    t = time.perf_counter()

    def _added_points(nm):
        """A part's mesh a stage handed over with its geometry unchanged (breathe adds `spill~breathe`): {attr key:
        values per captured vertex} of the point attributes the materials read that the capture lacks (none: {}), the
        part's capture kept. Each captured vertex is the dump's point at its position's float32 bits (points at one
        place must agree on those values). None when the stage changed more: `_geom` on the dump."""
        if nm not in hand_dumps or nm not in cap_mesh or cap_mesh[nm][1]["geom"] is None:
            return None
        c, r = cap_mesh[nm]
        g = r["geom"]
        d = _Dump(hand_dumps[nm])
        if d.meta.get("shape_keys"):                   # the stage keyed shapes (the strings): `_geom` on the dump
            return None
        gdocs = {**{k: v for k, (_, v) in group_src.items()}, **B["lit"]["groups"]}
        docs = [_doc_of(m, {}, mat_src, brw) for m in dict.fromkeys(r["materials"]) if m is not None]
        if _object_reads(docs, gdocs):                 # object attributes a stage writes: the hand-over branch's
            return None
        vals = {k: d.attr(k[5:]) for k in sorted(_reads(docs, gdocs))
                if k.startswith("attr:") and k not in g["attributes"]}
        vals = {k: v for k, v in vals.items() if v is not None}       # one the mesh lacks: Blender captures none
        if any(v[0] != "POINT" for v in vals.values()):
            return None
        nv, pos = g["vertices"], g["attributes"]["position"]
        P = np.frombuffer(_slice(c.bin, pos["offset"], nv * 12), np.float32).reshape(nv, 3)
        Q = np.ascontiguousarray(d["position"].astype(float) @ AXES3.T, np.float32)     # a permutation and a sign
        _, first, inv = np.unique(Q.view(np.dtype((np.void, 12))).reshape(-1), return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        for _, a in vals.values():                     # points at one place, told apart by nothing: one value
            if (a != a[first[inv]]).any():
                return None
        at = {Q[i].tobytes(): i for i in first}
        idx = [at.get(p.tobytes()) for p in P]
        if None in idx or len(set(idx)) != len(first):  # a point moved, added or gone: the geometry changed
            return None
        return {k: a[idx] for k, (_, a) in vals.items()}

    def write_track(o, kind, arm, why):
        """A shown static or skinned lit mesh's record, its arrays put into `blob` (None: nothing to draw)."""
        nm = o["name"]
        base_rec = {"name": nm, "kind": kind, "materials": None, "visible": _visible(o),
                    "aspect": (o.get("custom") or {}).get("mk_aspect"), "object": _object_rec(o),
                    "object_attrs": {}, "instance": None, "shown": None, "matrix": None, "armature": None,
                    "dqs": False}
        added = _added_points(nm) if kind == "static" else None
        if nm in hand_dumps and kind == "static" and added is None:  # (iii): the stage's, from its hand-over
            d = _Dump(hand_dumps[nm])
            mats = slots_of(o)
            gdocs = {**{k: v for k, (c, v) in group_src.items()}, **B["lit"]["groups"]}
            docs = [_doc_of(m, {}, mat_src, brw) for m in dict.fromkeys(mats) if m is not None]
            sk = S.shape_keys_of(o)
            base = d["shape_key_position"][0] if sk is not None and d.has("shape_key_position") else None
            g = _geom(d, _reads(docs, gdocs), len(mats), base=base, bends=sk is not None)
            if g is None:
                return None
            nv = len(g["src"])
            attrs, tris = _put_geom(blob, g)
            rec = dict(base_rec, materials=mats, vertices=nv, attributes=attrs, triangles=tris, slots=g["slots"],
                       morphs=None, bend=None, by_frame=None)
            if sk is not None and len(sk["blocks"]) > 1:
                idx, dl = _dump_morphs(d, sk["blocks"], d.meta.get("vertex_groups") or [])
                live = [j for j, i in enumerate(idx) if is_live(sk["name"], i)]
                if live:
                    rec["morphs"] = {"names": [sk["blocks"][idx[j]]["name"] for j in live],
                                     "deltas": blob.put((dl[live][:, g["src"]] @ AXES3.T).astype(np.float32), "f32"),
                                     "values": None}
            if sk is not None:                                       # it bends: the fit (v)
                rec["bend"] = bend_of(nm, nv, attrs, lambda: (g["src"], g["corner"], g["tri_loops"], d))
            rec["object_attrs"] = {k: {"offset": 0, "frames": n} for k in _object_reads(docs, gdocs)}
            report["native"].setdefault("stage meshes (iii)", []).append(nm)
        elif nm in handed["meshes"] and added is None:               # (iii): the stage's, borrowed
            brw.take("(iii) lit meshes", nm)
            r = _copy_record(blob, brw.mm, b_lit[nm])
            rec = dict(r, shown=None, **{k: base_rec[k] for k in ("visible", "object", "aspect")})
        else:
            c, r = cap_mesh[nm]
            g = r["geom"]
            if r["kind"] != kind:
                raise AssembleError(f"lit mesh {nm!r}: {kind} in the scene, {r['kind']} in its part")
            if g is None:                                            # an empty mesh: bake_lit holds nothing of it
                return None
            if kind == "skinned" and "joints" not in g["attributes"]:   # _skin refused it (over 8 bones)
                left[nm] = (r["why"], nm)
                return None
            mm = c.bin
            nv = g["vertices"]
            attrs, tris = _copy_geom(blob, mm, g["attributes"], g["triangles"], nv)
            for k, a in (added or {}).items():                       # a hand-over's new point attribute (breathe)
                attrs[k] = {"offset": blob.put(a, "f32"), "comp": int(a.shape[1]), "type": "f32"}
            rec = dict(base_rec, materials=r["materials"], vertices=nv, attributes=attrs, triangles=tris,
                       slots=g["slots"], morphs=None, bend=None, by_frame=None)
            if kind == "skinned":
                rec["armature"] = arm
                _copy_skin(blob, mm, g["attributes"], nv, attrs)
            sk = S.shape_keys_of(o)
            if g.get("morphs") and sk:
                m = g["morphs"]
                live = [j for j, i in enumerate(m["index"]) if is_live(sk["name"], i)]
                if live:
                    stride = nv * 12
                    runs = b"" if isinstance(blob, _NullBlob) else \
                        b"".join(_slice(mm, m["deltas"] + j * stride, stride) for j in live)
                    rec["morphs"] = {"names": [m["names"][j] for j in live], "deltas": blob.put_bytes(runs),
                                     "values": None}
            if kind == "skinned" or sk is not None:                  # it bends: the fit (v)
                def maps():
                    def u4(off, k):
                        return np.frombuffer(mm, "<u4", k, off).astype(np.int64)
                    return (u4(g["src"], nv), u4(g["corner"], g["corners"]),
                            u4(g["tri_loops"], 3 * g["triangles"]["count"]).reshape(-1, 3), _Dump(mesh_dirs[nm]))
                rec["bend"] = bend_of(nm, nv, attrs, maps)
            keys = r.get("object_reads") or []
            rec["object_attrs"] = {k: {"offset": 0, "frames": n} for k in keys}
            report["native"].setdefault("lit meshes (i, ii)", []).append(nm)
        rec["record"] = nm
        return rec
    for tr in shown_tracks:
        rec = write_track(*tr)
        if rec is not None:
            lit_meshes.append(rec)
    for o, why in flex_shown:
        nm = o["name"]
        mats = slots_of(o)
        wr = wt_recs.get(nm)
        lit_meshes.append({"name": nm, "kind": "by_frame",
                           "materials": wr["materials"] if wr else [m for i, m in enumerate(mats)
                                                                     if m not in mats[:i]] or [None],
                           "visible": _visible(o), "aspect": (o.get("custom") or {}).get("mk_aspect"),
                           "object": _object_rec(o), "object_attrs": {}, "instance": None, "shown": None,
                           "matrix": None, "armature": None, "dqs": False, "why": why, "vertices": None,
                           "attributes": None, "triangles": None, "slots": None, "morphs": None, "bend": None,
                           "by_frame": wr["by_frame"] if wr else {"geoms": [], "frames": [-1] * n}, "record": nm})
    blob.close()
    times["lit.bin"] = time.perf_counter() - t

    # ---------------------------------------------------------------- materials, groups, images
    t = time.perf_counter()
    mat_docs = {}                                       # the records read for this bake: written into in place
    for m in lit_mats:
        if m not in hand_mats and (m in handed["materials"] or m not in mat_src):
            brw.take("(iii) materials", m)
            mat_docs[m] = dict(B["lit"]["materials"][m], anim=[])
        else:
            mat_docs[m] = mat_src[m][1]

    def socket_value(owner, path, s):
        """A keyed or driven socket's value on frame0: its stored value, the evaluator's in each animated component."""
        v = [float(x) for x in s["value"]] if isinstance(s["value"], list) else [float(s["value"])]
        for i, j in slot_at.get((owner, path), []):
            v[i] = float(vals["slots"][0, j])
        return v
    for m, node, s, io, path in chans:                  # a driven socket's value on the export frame (iv)
        if m not in mat_docs:
            continue
        v = socket_value(m, path, s)
        for nd in mat_docs[m]["tree"]["nodes"]:
            if nd["name"] == node:
                for sock in nd["inputs" if io == "input" else "outputs"]:
                    if sock["identifier"] == s["identifier"]:
                        sock["value"] = v if isinstance(sock["value"], list) else v[0]
        mat_docs[m]["anim"].append({"node": node, "socket": s["identifier"], "io": io, "size": len(v), "offset": 0,
                                    "frames": n})
    if wchans:                                          # the frame0 values go into a copy, not the scene's world
        world = dict(world, tree=json.loads(json.dumps(world["tree"])))
    for node, s, io, path in wchans:                    # the world's the same (lit.world.anim)
        v = socket_value(world["name"], path, s)
        for nd in world["tree"]["nodes"]:
            if nd["name"] == node:
                for sock in nd["inputs" if io == "input" else "outputs"]:
                    if sock["identifier"] == s["identifier"]:
                        sock["value"] = v if isinstance(sock["value"], list) else v[0]
        world["anim"].append({"node": node, "socket": s["identifier"], "io": io, "size": len(v), "offset": 0,
                              "frames": n})
    all_groups = {k: v for k, (c, v) in group_src.items()}
    for k, v in list(sett["world_groups"].items()) + list(B["lit"]["groups"].items()):
        all_groups.setdefault(k, v)
    gs, ims, node_obs = _used(list(mat_docs.values()) + ([world] if world and world.get("tree") else []), all_groups)
    groups = {}
    for g in sorted(gs):
        if g in group_src:
            groups[g] = dict(group_src[g][1], anim=[])
        elif g in sett["world_groups"]:
            groups[g] = dict(sett["world_groups"][g], anim=[])
        else:
            brw.take("(iii) node groups", g)
            groups[g] = dict(B["lit"]["groups"][g], anim=[])
    for g, node, s, io, path in gchans:                 # a group's driven socket on the export frame, its rows
        if g not in groups:
            continue
        v = socket_value(g, path, s)
        groups[g] = dict(groups[g], tree=json.loads(json.dumps(groups[g]["tree"])))
        for nd in groups[g]["tree"]["nodes"]:
            if nd["name"] == node:
                for sock in nd["inputs" if io == "input" else "outputs"]:
                    if sock["identifier"] == s["identifier"]:
                        sock["value"] = v if isinstance(sock["value"], list) else v[0]
        groups[g]["anim"].append({"node": node, "socket": s["identifier"], "io": io, "size": len(v), "offset": 0,
                                  "frames": n})

    def make_images(names, dest):
        """bake_lit._image's numbering (the bake's sorted images): {name: record}, packed files cloned into `dest`."""
        out = {}
        for i, name in enumerate(sorted(names)):
            if name in image_src:
                c, r = image_src[name]
                folder = c.folder if c is not None else None     # None: a hand-over's, its file at `src`
            else:
                brw.take("(iii) images", name)
                r, folder = B["lit"]["images"][name], brw.folder
            r = dict(r)
            src = r.pop("src", None)
            f = r["file"]
            if f and f.startswith("images/"):           # packed or generated: a file of the part's, renumbered
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "image"
                r["file"] = f"images/{i:03d}_{os.path.splitext(safe)[0]}{os.path.splitext(f)[1]}"
                _clone(Path(src) if src else folder / f, dest / r["file"])
            elif r.get("project_file"):                 # a file inside the project the part was made in: this one's
                r["file"] = os.path.normpath(str(proj.root / r["project_file"]))
            r.pop("project_file", None)
            out[name] = r
        return out
    images = make_images(ims, blob_dir)
    times["materials"] = time.perf_counter() - t

    t = time.perf_counter()
    # ---------------------------------------------------------------- the look records
    look_mats = {}
    for o in looks:
        sl = [m for m in slots_of(o, evaluated=False) if m is not None]
        look_mats[o["name"]] = sl + [m for m in dict.fromkeys(sl) if (_doc_of(m, mat_docs, mat_src, brw) or {}).get(
            "settings", {}).get("use_nodes") and _doc_of(m, mat_docs, mat_src, brw).get("tree") is not None] + \
            [m for m in eval_slots.get(o["name"], []) if m is not None]   # looks_build._materials: its Set Material
    baked = {e["name"] for e in nodes} | {e["name"] for e in by_frame}
    objects = []
    for o in looks:
        nm = o["name"]
        kind, why = how[nm]
        rng = _ranges(shows[nm])
        if kind is not None and nm not in baked:
            kind, why = None, "never shows in the clip" if not rng else "not exported"
        colls, props = _record(S, o)
        node_docs = [_doc_of(m, mat_docs, mat_src, brw) for m in dict.fromkeys(slots_of(o)) if m is not None]
        objects.append({"name": nm, "type": o["type"], "collections": colls, "props": props, "text": S.is_type(o),
                        "soft": _is_soft([d for d in node_docs if d and d["settings"].get("use_nodes")]),
                        "materials": look_mats[nm], "shadow": shadow_of(o), "baked": kind,
                        **({"why": why} if why else {}), "shows": rng})
    if shadow_default:
        report["notes"].append(f"objects[].shadow: {len(shadow_default)} objects in no part's capture of objects: "
                               "Blender's default (True) written")
    wb_mats = {}
    wb_groups = dict(all_groups)
    wb_images = dict(images)
    wb_memo = {}
    for o in looks:
        for m in look_mats[o["name"]]:
            if m in wb_mats:
                continue
            d = _doc_of(m, mat_docs, mat_src, brw)
            if d is None:
                raise AssembleError(f"material {m!r}: in no part and not handed over")
            _, ims2, _ = _used([d], wb_groups, wb_memo)
            for im in ims2:
                if im not in wb_images:
                    if im not in image_src:
                        brw.take("(iii) images", im)
                    wb_images[im] = (image_src.get(im) or (None, B["lit"]["images"].get(im)))[1]
            wb_mats[m] = _workbench_material(d, wb_groups, wb_images)

    tints = []
    for lk in [lk for e in shots for lk in (e.get("styles") or {}).values()] + \
            [lk for w in S.scene_json("mk_medium", "[]") for lk in (w.get("styles") or {}).values()]:
        for layer in ((lk or {}).get("silhouette") or {}).get("tint") or []:
            pair = (layer["object"], layer["prop"])
            if pair not in tints:
                tints.append(pair)
    ring_tab = S.scene_json("mk_rings", "{}")
    if any(r["center"]["mode"] != "frame" for r in ring_tab.get("rings") or []):
        raise AssembleError("point rings are not implemented natively")

    # ---------------------------------------------------------------- the lit section's per-frame records
    for rec in lit_meshes:                           # bake.bin's lit order: attributes, shown, matrix, morph values
        rec["object_attrs"] = {k: dict(v, offset=at()) for k, v in rec["object_attrs"].items()}
        rec["matrix"] = {"offset": at(), "frames": n}
        if rec.get("morphs"):
            rec["morphs"]["values"] = at()
    points = {}
    table, points_error = _points(proj, fps, frame0, n,      # the build's cache (beside the bend store), else the bake's
                                  Path(bend_store).parent / "points" if bend_store is not None
                                  else out_dir.with_name(out_dir.name + ".points"))
    for key, expr, runs in table:
        points[key] = {"expr": expr, "offset": at(), "frames": runs, "errors": []}
    lit_lights = []
    for o in lights:
        if not (always[o["name"]] or shows[o["name"]].any()):
            continue
        L = S.lights[o["data"]]["props"]
        lit_lights.append({"name": o["name"], "type": L["type"], "shape": L.get("shape") if L["type"] == "AREA" else None,
                           "use_shadow": L.get("use_shadow"), "visible": _visible(o),
                           "aspect": (o.get("custom") or {}).get("mk_aspect"),
                           "props": _light_props(L),
                           "frames": n, "offset": at()})
    lit_cams = {c: {"type": S.cameras[ob[c]["data"]]["props"]["type"], "offset": at()} for c in cams}
    for m in mat_docs.values():
        for a in m["anim"]:
            a["offset"] = at()
    for a in (world or {}).get("anim") or []:
        a["offset"] = at()
    for gd in groups.values():
        for a in gd["anim"]:
            a["offset"] = at()
    node_objects = {nm: {"offset": at(), "frames": n} for nm in sorted(node_obs)}
    render_settings = {}
    for o, why in flex_shown:
        ch = []
        for md in o.get("modifiers", []):
            p = md["props"]
            if p.get("show_viewport") != p.get("show_render"):
                ch.append(f"{md['name']}: shown as in renders")
            if md["type"] in ("SUBSURF", "MULTIRES") and p.get("levels") != p.get("render_levels"):
                ch.append(f"{md['name']}: level {p.get('render_levels')}")
        if o["type"] in ("CURVE", "FONT", "SURFACE"):
            d = S.curves[o["data"]]["props"]
            for a in ("resolution_u", "resolution_v"):
                if d.get("render_" + a) and d.get("render_" + a) != d.get(a):
                    ch.append(f"{a} {d['render_' + a]}")
        if ch:
            render_settings[o["name"]] = ch
    left_out = [{"name": nm, "why": why, "shows": []} for nm, (why, of) in sorted(left.items())]
    records = {}
    look_names = {o["name"] for o in looks}
    for rec in lit_meshes + [{"record": r["name"]} for r in screen_recs]:
        if rec["record"] not in look_names and rec["record"] not in records:
            colls, props = _record(S, ob[rec["record"]])
            records[rec["record"]] = {"collections": colls, "props": props}

    lut_files, view_lut, looks_lut = _luts(S, sett["view"], maker, luts, brw, report)
    screen_doc = None
    if screen_objs:                 # bake_lit._screen_doc: the screen pass (its LUT: the looks' Standard view)
        from ..core import screentype as SR
        lut_files["screen_lut.bin"] = lut_files["looks_lut.bin"]
        screen_doc = {"lut": {"file": "screen_lut.bin", **{k: looks_lut[k] for k in ("n", "lo", "hi")}},
                      "zero": looks_lut["zero"], "floor": looks_lut["floor"],
                      "view": {"transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0, "curve": False,
                               "display": sett["view"]["display"]},
                      "cameras": {o["name"]: {"type": "ORTHO", "ortho_scale": SR.ortho_scale(tuple(o["size"])),
                                              "sensor_fit": "AUTO", "clip": [0.1, 100.0], "size": list(o["size"]),
                                              "matrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0]}
                                  for o in outputs},     # at z = 10 looking down -z (glTF axes: y = 10)
                      "pass": {"engine": "BLENDER_EEVEE_NEXT", "film_transparent": True, "lights": False,
                               "world": "black", "motion_blur": False, "dither": 0.0, "compositing": False,
                               "use_raytracing": False, "samples": {"default": 16, "looks": _look_samples(S)}},
                      "format": {"file_format": "PNG", "color_mode": "RGBA", "color_depth": 8, "alpha": "STRAIGHT"},
                      "meshes": [{"name": r["name"], "kind": "by_frame", "materials": r["materials"] or [None],
                                  "visible": _visible(ob[r["name"]]), "aspect": r["aspect"],
                                  "object": _object_rec(ob[r["name"]]), "instance": None, "shown": 0,
                                  "matrix": {"offset": 0, "frames": 1}, "armature": None, "dqs": False,
                                  "why": "screen type", "vertices": None, "attributes": None, "triangles": None,
                                  "slots": None, "morphs": None, "bend": None, "by_frame": r["by_frame"],
                                  "show": r["show"], "knockout": r["knockout"], "negative": r["negative"],
                                  "record": r["name"]} for r in screen_recs],
                      "left_out": screen_left}
    lit_doc = {"file": "lit.bin", "view": {**sett["view"], **view_lut}, "film": sett["film"], "render": sett["render"],
               "eevee": sett["eevee"], "world": world,
               "lights": lit_lights, "materials": mat_docs, "groups": groups, "images": images, "cameras": lit_cams,
               "objects": node_objects, "meshes": lit_meshes, "left_out": left_out, "records": records,
               "screen": None, "points": points, "points_error": points_error, "render_settings": render_settings,
               "check": None if bf is None else {
                   "frames": bf.check, "fit_frames": bf.fit, "native": True,
                   "meshes": None if rows else check_meshes()}}       # with the walk: after it (membership)
    if "spans" in lit_doc["view"]:                      # after lut, zero and floor, as bake_lit writes it
        lit_doc["view"]["spans"] = lit_doc["view"].pop("spans")
    tint_recs = [{"object": h, "prop": p, "offset": at()} for h, p in tints]
    doc = {"version": 5, "fps": fps, "frame0": frame0, "frames": n, "duration": proj.duration, "glb": "scene.glb",
           "outputs": outputs, "cut": cut, "shots": shots, "freezes": freezes, "armatures": armatures,
           "nodes": nodes, "shown": [], "morphs": morphs, "cameras": cameras, "by_frame": by_frame,
           "objects": objects,
           "blocks": [{"name": b["name"], "why": why, "shows": _ranges(shows[b["name"]])} for b, why in blocks],
           "materials": wb_mats, "rings": {"table": ring_tab or None, "points": {}, "errors": {}},
           "workbench": sett["workbench"], "screen": len(screen_objs), "medium": S.scene_json("mk_medium", "[]"),
           "looks": {"tints": tint_recs, "lut": looks_lut}, "lit": lit_doc, "per_frame": []}
    times["records"] = time.perf_counter() - t
    t = time.perf_counter()
    with open(blob_dir / "bake.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False))   # one shot: C's encoder (json.dump streams in Python)
    open(blob_dir / "bake.bin", "wb").close()
    if screen_doc is not None and not rows:             # no walk: the screen rows into the static bake.bin
        doc["per_frame"] += _screen_rows(blob_dir / "bake.bin", screen_doc, n)
        doc["lit"]["screen"] = screen_doc
        with open(blob_dir / "bake.json", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, ensure_ascii=False))
    if rows:                                            # the walk decides which of these show and which blocks move
        rib = {o["name"]: _ribbon(o, group_src) for o, _ in flex_shown if _ribbon_group(o)}
        gdocs = {**{k: v for k, (c, v) in group_src.items()}, **B["lit"]["groups"]}
        reads = {o["name"]: sorted(_reads([d for d in (_doc_of(m, mat_docs, mat_src, brw) for m in
                                                       dict.fromkeys(slots_of(o)) if m is not None) if d], gdocs))
                 for o, _ in flex_shown}            # what its materials read off the mesh (bake_lit._reads)
        with open(blob_dir / "members_in.json", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"objects": hide_names, "shape_keys": sk_names, "ribbons": rib, "reads": reads,
                                 "clip_frames": {nm: r["clip_frames"] for nm, r in wt_recs.items()}},
                                ensure_ascii=False))
    for f, src in lut_files.items():
        _clone(src, blob_dir / f)
    times["write"] = time.perf_counter() - t
    report["static"] = str(blob_dir)
    report["sizes"] = {"lit.bin": (blob_dir / "lit.bin").stat().st_size,
                       "bake.json": (blob_dir / "bake.json").stat().st_size}
    report["counts"] = {"lit meshes": len(lit_meshes), "materials": len(mat_docs), "groups": len(groups),
                        "images": len(images), "objects": len(objects), "nodes": len(nodes), "by_frame": len(by_frame)}
    times["static"] = time.perf_counter() - t_all

    # ---------------------------------------------------------------- the rows: mkr-rig bake
    if rows:
        t = time.perf_counter()
        walk_dirs = {k: v for k, v in {**mesh_dirs, **eval_dirs}.items() if k not in wt_recs}  # world type: copied

        def compose_bends():
            got = fits()
            for nm, maps in bend_maps.items():
                f = got.get(nm)
                if f is not None and "error" not in f:
                    bend_done[nm] = _bend_tables(f, *maps())
        if bend_maps:   # the fits composed with the candidates' maps on a thread while the walk (a process) runs
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                side = pool.submit(compose_bends)
                report["rows"] = _rows(scene_dir, S, blob_dir, out_dir, walk_dirs, remap, rig_bin, clip)
            side.result()
            bend_maps.clear()
        else:
            report["rows"] = _rows(scene_dir, S, blob_dir, out_dir, walk_dirs, remap, rig_bin, clip)
        if clip:
            report["clip"] = str(out_dir.parent / "clip.json")
        times["rows"] = time.perf_counter() - t
        shutil.rmtree(blob_dir, ignore_errors=True)
        # ------------------------------------------------------------ membership: what the walk found shows
        t = time.perf_counter()
        with open(out_dir / "members.json", encoding="utf-8") as fh:
            mem = json.load(fh)
        for f in ("members.json", "members_in.json"):  # the walk's notes to the assembler: not the bake's
            (out_dir / f).unlink(missing_ok=True)
        with open(out_dir / "bake.json", encoding="utf-8") as fh:
            D = json.load(fh)
        live_blocks = {k: set(i for i, on in enumerate(v) if on is True) if v and isinstance(v[0], bool) else set(v)
                       for k, v in mem["live"].items()}
        rng_of = {k: [list(r) for r in v] for k, v in mem["shows"].items()}
        kept = {e["name"] for e in D["nodes"]} | {e["name"] for e in D["by_frame"]}
        for rec in D["objects"]:                     # bake._baked with the clip's frames
            kind, why = how[rec["name"]]
            rng = rng_of.get(rec["name"], [])
            if kind is not None and rec["name"] not in kept:
                kind, why = None, "never shows in the clip" if not rng else "not exported"
            rec.pop("why", None)
            rec.update(baked=kind, **({"why": why} if why else {}), shows=rng)
        for b in D["blocks"]:
            b["shows"] = rng_of.get(b["name"], [])
        for k in ("lit meshes (i, ii)", "stage meshes (iii)", "bend fit (v)"):
            report["native"].pop(k, None)
        if bf is not None:
            D["lit"]["check"]["meshes"] = check_meshes()
        by_name = {tr[0]["name"]: tr for tr in shown_tracks}
        blob = _Blob(out_dir / "lit.static.bin")     # the members' static part, the live morph rows only
        blob.put_bytes(screen_bytes)                 # the screen words' arrays first, at 0 (their offsets)
        for rec in D["lit"]["meshes"]:
            if rec["kind"] == "by_frame":
                continue
            r2 = write_track(*by_name[rec["name"]])
            for k in ("vertices", "attributes", "triangles", "slots", "bend"):
                rec[k] = r2[k]
            if ((rec.get("morphs") or {}).get("names") or None) != ((r2.get("morphs") or {}).get("names") or None):
                raise AssembleError(f"lit mesh {rec['name']!r}: the walk's live morphs are not the assembler's")
            if rec.get("morphs"):
                rec["morphs"]["deltas"] = r2["morphs"]["deltas"]
        blob.fh.write(b"\0" * (-blob.size % 4096))   # page-aligned: the walk's by-frame part is shared, not copied
        base = blob.size = blob.size + (-blob.size % 4096)
        blob.fh.flush()
        with open(out_dir / "lit.bin", "rb") as src:  # the walk's by-frame part, from 0
            _append_clone(src, blob.fh, base)
        blob.close()
        os.replace(out_dir / "lit.static.bin", out_dir / "lit.bin")
        for rec in D["lit"]["meshes"]:
            for gm in ((rec.get("by_frame") or {}).get("geoms") or []) if rec["kind"] == "by_frame" else []:
                for a in gm["attributes"].values():  # position, normal and what the materials read (mk_pv, mk_s)
                    a["offset"] += base
                gm["triangles"]["offset"] += base
        if screen_doc is not None:                   # the screen layer: the walk plans no lit.screen; its rows after
            D["per_frame"] += _screen_rows(out_dir / "bake.bin", screen_doc, n)
            D["lit"]["screen"] = screen_doc
        mats2 = []
        for rec in D["lit"]["meshes"] + ((D["lit"].get("screen") or {}).get("meshes") or []):
            mats2 += [m for m in rec["materials"] or [] if m is not None and m not in mats2]
        L = D["lit"]
        L["materials"] = {m: v for m, v in L["materials"].items() if m in mats2}
        gs2, ims2, obs2 = _used(list(L["materials"].values()) + ([L["world"]] if (L.get("world") or {}).get("tree")
                                                                  else []), all_groups)
        L["groups"] = {g: v for g, v in L["groups"].items() if g in gs2}
        L["objects"] = {k: v for k, v in L["objects"].items() if k in obs2}
        if set(ims2) != set(L["images"]):
            shutil.rmtree(out_dir / "images", ignore_errors=True)
            L["images"] = make_images(ims2, out_dir)
        with open(out_dir / "bake.json", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(D, ensure_ascii=False))
        report["members"] = {"lit meshes": len(L["meshes"]), "nodes": len(D["nodes"]), "by_frame": len(D["by_frame"])}
        times["membership"] = time.perf_counter() - t
    times["total"] = time.perf_counter() - t_all
    report["times"] = {k: round(v, 3) for k, v in times.items()}
    say("native bake", report["times"])
    return report


def _doc_of(m, mat_docs, mat_src, brw):
    if m in mat_docs:
        return mat_docs[m]
    if m in mat_src:
        return mat_src[m][1]
    if m in brw.doc["lit"]["materials"]:
        brw.take("(iii) materials", m)
    return brw.doc["lit"]["materials"].get(m)


FICLONERANGE = 0x4020940D                       # linux/fs.h: _IOW(0x94, 13, struct file_clone_range)


def _append_clone(src, dst, at):
    """The whole of file `src` into file `dst` at the page-aligned offset `at`: its extents shared (FICLONERANGE: btrfs,
    XFS) where the filesystem can, else copied."""
    import fcntl
    import struct
    try:
        fcntl.ioctl(dst.fileno(), FICLONERANGE, struct.pack("qQQQ", src.fileno(), 0, 0, at))
        return
    except OSError:                              # another filesystem, or one that cannot share these extents
        pass
    dst.seek(at)
    shutil.copyfileobj(src, dst, 1 << 24)


def _clone(src, dst):
    """A reflink copy where the filesystem has them, else a copy."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["cp", "--reflink=auto", str(src), str(dst)], capture_output=True)
    if r.returncode:
        shutil.copyfile(src, dst)


def _points(proj, fps, frame0, n, store):
    """The layers' points (`core.transition.demands` on the project's tables): ([(key, expression, [[k0, k1, shot],
    ...])], error or None), kept in the folder `store` as `<key>.json`, the key a hash of the tables, fps, frame0 and
    the frame count (seconds of Python on a long project: a build of the same tables never pays them twice, whatever
    its output folder)."""
    import hashlib
    from ..core import palette as PAL
    from ..core import transition as TR
    from ..blender.build import reads as RD
    with RD.derived("cut"):
        key = hashlib.sha256(json.dumps([proj.data, fps, frame0, n], sort_keys=True, default=str).encode()).hexdigest()
        cache_file = Path(store) / f"{key}.json"
        try:
            with open(cache_file, encoding="utf-8") as fh:
                got = json.load(fh)
            return [tuple(x) for x in got["points"]], got["error"]
        except (OSError, ValueError):
            pass
        look = proj.data.get("look", {})
        error = None
        try:
            pl = TR.plan(proj.data, fps, frame0, PAL.get(look.get("palette", "rose-pine-moon"), look.get("slots")))
            dem = TR.demands(pl) if TR.has_effects(pl) else {}
        except TR.TransitionError as e:
            dem, error = {}, str(e)
    shots_of = {}
    for f, items in dem.items():
        for it in items:
            if it["kind"] == "point" and 0 <= int(f) - frame0 < n:
                shots_of.setdefault(it["key"], (it["expr"], {}))[1][int(f) - frame0] = it["shot"]
    out = []
    for k in sorted(shots_of):
        expr, sh = shots_of[k]
        runs = []
        for f in sorted(sh):
            if runs and runs[-1][1] == f and runs[-1][2] == sh[f]:
                runs[-1][1] = f + 1
            else:
                runs.append([f, f + 1, sh[f]])
        out.append((k, expr, runs))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(f"{key}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"points": out, "error": error}, fh, ensure_ascii=False)
    os.replace(tmp, cache_file)
    return out, error


def native_refuses(ctx):
    """What the native bake refuses that the project's tables already tell (`ctx.data`), before any stage runs
    (mkmmd.native.build.refusal): a sentence, or None."""
    from ..core import rings as RG
    data = ctx.data
    try:
        rings = RG.normalize(data.get("ring", []), getattr(ctx, "palette", None))
    except Exception:  # noqa: BLE001 - a bad table is the shots stage's to report
        rings = []
    if any(r["center"]["mode"] != "frame" for r in rings):
        return "a [[ring]] centred on a point is not baked natively (point rings)"
    from ..blender.build import text as TX
    from . import worldtype as WT
    return WT.refusal(data, TX._outputs(ctx))  # extends resolved, per output: screen type, block type, states, words


def stage_work(S, caps):
    """What the stages made or changed after their parts (kind iii), as far as the scene file tells: the meshes of no
    part, and the meshes a stage changed: another vertex count or other shape key blocks than the part's fragment
    holds, or custom properties the part's object did not have (perform's strings: shape keys, `mk_amp`, `mk_u0`...,
    with the `mk_u` attribute and rebuilt materials, which the scene file does not show); and the materials a part
    holds of those (a stage that changes a mesh rebuilds its materials: perform's strings).
    {"meshes": [...], "materials": [...]}; a mesh of no part takes its materials from the stage anyway."""
    owner = {nm: c for c in caps for nm in c.objects}
    meshes, mats = [], []
    for nm in S.order:
        o = S.objects[nm]
        if o["type"] != "MESH":
            continue
        c = owner.get(nm)
        if c is None:
            meshes.append(nm)
            continue
        me = S.meshes.get(o["data"], {})
        sk = S.keys.get(me.get("shape_keys")) if me.get("shape_keys") else None
        now = (me.get("vertices"), [b["name"] for b in sk["blocks"]] if sk else None)
        if c.frag_meshes.get(o["data"]) != now or not set(o.get("custom") or {}) <= c.frag_custom.get(nm, set()):
            meshes.append(nm)
            r = c.meshes.get(nm)
            mats += [m for m in (r["materials"] if r else []) if m is not None and m not in mats]
    return {"meshes": meshes, "materials": mats}


def _ribbon_group(o):
    """The `mk_ribbon_` geometry node group of a ribbon object's NODES modifier (ribbons.py), else None."""
    for md in o.get("modifiers", []):
        g = (md["props"].get("node_group") or {}).get("name") if md["type"] == "NODES" else None
        if g and g.startswith("mk_ribbon_"):
            return md, g
    return None


def _ribbon(o, group_src):
    """members_in.json's "ribbons" entry of a ribbon object (agreed with the walk's by-frame ribbon maker): the
    constants of its node group (ribbon_nodes.tree) read off the group's graph, the float32 values Blender evaluates
    (the group's record is its part's in a native build, the whole-scene capture's after Blender's): the profile
    circle's Resolution, the half width (the radius's multiplier), the profile's x scale (aspect), the resample
    distance (spacing), the distance from an end under which segments are cut (near) and the Cuts multiplier there
    (CAP_CUTS), the cap length in radii (the multiplier under the 1e-6 floor), the Set Material nodes (materials),
    and the modifier's property ids of Grow, Tail, Thick."""
    md, g = _ribbon_group(o)
    if g not in group_src:
        raise AssembleError(f"ribbon {o['name']!r}: no capture holds its node group {g!r} (ribbon_nodes.tree)")
    rec = group_src[g][1]
    nodes = {nd["name"]: nd for nd in rec["tree"]["nodes"]}
    into = {(l[2], l[3]): nodes[l[0]] for l in rec["tree"]["links"]}
    of = lambda kind: [nd for nd in nodes.values() if nd["bl_idname"] == kind]

    def math(nd, op):
        """A math node `op` with one operand linked: (the node linked into it, the other operand's value)."""
        lk = [s for s in nd["inputs"][:2] if s["linked"]]
        free = [s for s in nd["inputs"][:2] if not s["linked"]]
        if nd["bl_idname"] != "ShaderNodeMath" or nd["props"].get("operation") != op or len(lk) != 1:
            raise KeyError(nd["name"])
        return into[(nd["name"], lk[0]["identifier"])], float(free[0]["value"])
    try:
        (circle,), (sub,), (shape,) = (of(k) for k in ("GeometryNodeCurvePrimitiveCircle", "GeometryNodeSubdivideCurve",
                                                       "GeometryNodeTransform"))
        res = int(next(s["value"] for s in circle["inputs"] if s["identifier"] == "Resolution"))
        aspect = float(next(s["value"] for s in shape["inputs"] if s["identifier"] == "Scale")[0])
        cut, cuts = math(into[(sub["name"], "Cuts")], "MULTIPLY")
        _, near = math(cut, "LESS_THAN")
        ceil, _ = math(into[(into[(sub["name"], "Curve")]["name"], "Count")], "ADD")
        _, spacing = math(math(ceil, "CEIL")[0], "DIVIDE")
        floor = next(nd for nd in of("ShaderNodeMath") if nd["props"].get("operation") == "MAXIMUM"
                     and any(not s["linked"] and abs(s["value"] - 1e-6) < 1e-9 for s in nd["inputs"][:2]))
        radius, cap = math(into[(floor["name"], "Value")], "MULTIPLY")
        _, half = math(radius, "MULTIPLY")
    except (StopIteration, KeyError, ValueError):
        raise AssembleError(f"ribbon {o['name']!r}: node group {g!r} is not ribbon_nodes.tree's") from None
    ins = {name: ident for io, name, ident, *_ in rec["interface"] if io == "INPUT" and name in ("Grow", "Tail", "Thick")}
    return {"resolution": res, "half": half, "aspect": aspect, "spacing": spacing, "near": near, "cap": cap,
            "cap_cuts": int(cuts), "materials": len(of("GeometryNodeSetMaterial")), "inputs": ins,
            "modifier": md["name"]}


def _screen_rows(bin_path, screen_doc, n):
    """bake_lit's rows of the screen words, appended to bake.bin: `shown` (1 where the word has a geometry, n floats)
    and one identity `matrix` (the rest mesh is in the world), their float offsets into the records; returns the
    per_frame marks of the shown rows."""
    marks = []
    with open(bin_path, "ab") as fh:
        at = fh.tell() // 4
        for rec in screen_doc["meshes"]:
            sh = (np.asarray(rec["by_frame"]["frames"]) >= 0).astype("<f4")
            fh.write(sh.tobytes())
            fh.write(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], "<f4").tobytes())
            rec["shown"], rec["matrix"] = at, {"offset": at + n, "frames": 1}
            marks.append([at, 1])                   # bake.json's per_frame: the shown row, one float a frame
            at += n + 12
    return marks


def _look_samples(S):
    """bake_lit.look_samples: {shot name or "medium <i>": {output: n}}, the samples each look of the shot table and of
    the [[medium]] windows asks of the screen pass (a spec's `samples`)."""
    samples = {}
    for key, tab in (("name", "mk_shots"), ("index", "mk_medium")):
        for e in S.scene_json(tab, "[]"):
            for out, look in (e.get("styles") or {}).items():
                for spec in (look or {}).values():
                    if isinstance(spec, dict) and spec.get("samples"):
                        name = e["name"] if key == "name" else f"medium {e['index']}"
                        samples.setdefault(name, {})[out] = int(spec["samples"])
    return samples


def _rows(scene_dir, S, static, out_dir, mesh_dirs, remap, rig_bin, clip=False):
    """`mkr-rig bake SCENE STATIC OUT`: the rows and by-frame meshes into `out_dir` beside the static files."""
    rig_bin = _rig_bin(rig_bin)
    work = static.with_name(static.name + ".inputs")       # beside the static folder: mkr-rig copies all of that
    shutil.rmtree(work, ignore_errors=True)
    md = work / "meshes"
    md.mkdir(parents=True)
    for nm, d in mesh_dirs.items():
        os.symlink(os.path.abspath(d), md / nm)
    bones = work / "bone_names.json"
    from ..core import bonemap
    doc = {}
    for o in S.doc["objects"]:
        if o["type"] == "ARMATURE" and o.get("pose"):
            names = {pb["name"]: ((pb.get("custom") or {}).get("mmd_bone") or {}).get("name_j", "") or ""
                     for pb in o["pose"]["bones"]}
            doc[o["name"]] = bonemap.build_map(names)
    with open(bones, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False))
    cmd = [str(rig_bin), "bake", str(scene_dir), str(static), str(out_dir), "--bones", str(bones), "--meshes", str(md)]
    if clip:
        cmd.append("--clip")
    for a, b in remap:
        cmd += ["--remap", f"{a}={b}"]
    shutil.rmtree(out_dir, ignore_errors=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        said = r.stderr.strip() or r.stdout.strip()
        raise (AssembleRefusal if "implemented" in said else AssembleError)(f"mkr-rig bake failed: {said}")
    shutil.rmtree(work, ignore_errors=True)
    with open(Path(out_dir).parent / "walk.json", "w", encoding="utf-8") as fh:   # a camera-only bake walks again
        json.dump({"meshes": {nm: os.path.abspath(d) for nm, d in mesh_dirs.items()}, "bones": doc,
                   "remap": [list(r) for r in remap]}, fh, ensure_ascii=False)
    return r.stdout
