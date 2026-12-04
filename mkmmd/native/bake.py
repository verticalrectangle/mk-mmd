"""The bake folder written without Blender (docs/native_build.md, "The native bake"; the design and the sorted table
of every record: ~/mk-scratch/native/specs/native_bake.md).

`assemble(scene_dir, parts, out_dir, project=...)` writes a whole `.bake` folder (specs/bake.md) from

- the scene as the stages left it (a scene file: `scene.json` and its key arrays),
- the parts' captures (`mkmmd/blender/part_dump.py`: each part's `lit.json`, `lit.bin`, `images/`, `meshes/`), merged
  in the build's order for their names (`mkmmd.native.parts.merge_all`),
- `mkr-rig bake` for the per-frame rows and the by-frame meshes (`bakerows`), which reads its plan off the static
  bake.json written here (names, kinds, and placeholder offsets in Blender's order of bake.bin),
- and, FOR NOW, a bake Blender wrote (`borrow`) for what is not native yet, each named in the report: what a stage
  makes or changes after its parts (kind iii: `handed`), the bend fit and the self-check (v), the scene-level
  captures (vi: the view LUTs, the view/film/render/EEVEE/world records, Workbench's studio light), scene.glb (vii).

What is computed here (kinds i, ii, iv): every record of bake.json but those borrowed (the clip, the cut, the shot
table, the outputs, the look records of every object with their materials and `baked`, Workbench's material records,
the armatures, meshes and cameras the clip shows and how, the lit meshes, materials, node groups and images), and
lit.bin's static part: slices of the parts' blobs copied (no recomputation), the morph rows the clip moves chosen,
the images renumbered. Per-frame facts that decide which records exist (whether a mesh shows on some frame, which
shape keys move it, a driven node value on the export frame) come from the evaluator (`mkmmd.native.rig`).
No Blender, no per-frame or per-vertex Python loop.
"""

from __future__ import annotations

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
# What is taken from the borrowed bake (a Blender bake of the same scene) until it is native: files (vi, vii), and
# bake.json's scene-level settings (vi).
BORROWED_FILES = ("view_lut.bin", "looks_lut.bin", "scene.glb")
BORROWED_LIT = ("view", "film", "render", "eevee", "world")
# Everything a native bake still takes from the borrowed bake, by kind (specs/native_bake.md): kept in step with the code.
BORROWED = ("(vi) view_lut.bin, looks_lut.bin, lit.view/film/render/eevee/world, workbench, looks.lut",
            "(vii) scene.glb (and the meshes' vertex spaces read off it)",
            "(v) the bend fit of every skinned or shape-keyed lit mesh (attributes fan, bend and the bend record)",
            "(iii) what stages make or change after their parts: their lit meshes, materials, node groups and images, "
            "their meshes' material slots and vertex spaces (perform's strings, yarn, wear's strap)",
            "materials of objects whose part captures no slots (curves)")


def borrowed():
    """What a native bake still takes from a Blender bake of the same scene, one line per kind (`BORROWED`): what a
    build without `borrow` (MK_NATIVE_BORROW) names when it refuses."""
    return list(BORROWED)


class AssembleError(RuntimeError):
    pass


# ================================================================================================= the scene file
class _Scene:
    """What the assembler reads of a scene file's `scene.json`: objects by name in the scene's order, collections,
    animation (which properties are keyed or driven)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / "scene.json", encoding="utf-8") as fh:
            self.doc = d = json.load(fh)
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
        self.materials = {self.mt(k): _rename_doc(v, ob) for k, v in self.lit["materials"].items()}
        self.groups = {k: _rename_doc(v, ob) for k, v in self.lit["groups"].items()}
        self.objects = [self.ob(n) for n in self.meta["objects"]]
        self.mesh_dirs = {self.ob(k): self.folder / v for k, v in (self.meta.get("meshes") or {}).items()}
        with open(self.folder / "scene" / "scene.json", encoding="utf-8") as fh:
            frag = json.load(fh)
        me, ks = mapping.get("meshes", {}), mapping.get("shape_keys", {})
        keys = {ks.get(k["name"], k["name"]): [b["name"] for b in k["blocks"]] for k in frag.get("shape_keys", [])}
        self.frag_meshes = {me.get(m["name"], m["name"]): (m["vertices"], keys.get(ks.get(m["shape_keys"],
                                                                                         m["shape_keys"])))
                            for m in frag.get("meshes", [])}   # what stage_work compares the scene's meshes with
        self.frag_custom = {self.ob(o["name"]): set(o.get("custom") or {}) for o in frag.get("objects", [])}


def _rename_doc(doc, ob):
    """A material or group record with the part's object names made the scene's (an Object pointer in a node's
    props: a Texture Coordinate node's object)."""
    if not ob:
        return doc
    tree = doc.get("tree")
    for n in (tree or {}).get("nodes", []):
        o = n["props"].get("object")
        if isinstance(o, dict) and o.get("name") in ob:
            n["props"]["object"] = dict(o, name=ob[o["name"]])
    return doc


# ================================================================================================= lit.bin
class _Blob:
    """lit.bin being written (bake_lit._Blob): arrays appended 16-byte aligned; a copy is a slice of a mapped blob."""

    def __init__(self, path):
        self.fh = open(path, "wb")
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


def _used(docs, groups):
    """(groups, images, objects) the graphs reach, groups followed."""
    gs, ims, obs, todo = set(), set(), set(), [d["tree"] for d in docs if d and d.get("tree")]
    while todo:
        t = todo.pop()
        for n in t["nodes"]:
            if n.get("image"):
                ims.add(n["image"])
            o = n["props"].get("object")
            if isinstance(o, dict) and o.get("name"):
                obs.add(o["name"])
            g = n.get("group")
            if g and g not in gs:
                gs.add(g)
                if g in groups:
                    todo.append(groups[g]["tree"])
    return gs, ims, obs


def _channels(S, kind, owner, doc):
    """bake_lit._channels on the scene file: [(node, input/output socket record, io, path)] of the material's (or
    group's) sockets whose value is keyed or driven, in sorted path order."""
    owners = [(kind, owner, "node_tree"), (kind, owner, None)] if kind == "materials" else [(kind, owner, None)]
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
def _values(scene_dir, S, frames, hide, keys, objects, slots):
    """The evaluator's values the static part depends on: `hide_render` [F, N] of `hide`, the shape key values of the
    datablocks `keys` [F, K] each, `objects`' world matrices on the first frame, `slots` on the first frame."""
    from . import rig
    sc = rig.open(scene_dir)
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


def _gl(m):
    A = np.eye(4)
    A[:3, :3] = AXES3
    return A @ np.asarray(m, float) @ A.T


def _glb_doc(path):
    with open(path, "rb") as fh:
        head = fh.read(20)
        n = int.from_bytes(head[12:16], "little")
        return json.loads(fh.read(n))


def _vertex_spaces(glb, names, rest, world0):
    """bake.vertex_spaces: "local" or "world" for each exported mesh, from scene.glb's POSITION bounds against the
    mesh's rest vertices (`rest[name]`, Blender axes) in its own space or in the world on the export frame."""
    doc = _glb_doc(glb)
    out = {}
    want = set(names)
    for node in doc.get("nodes", []):
        n = node.get("name")
        if n not in want or "mesh" not in node:
            continue
        acc = [doc["accessors"][p["attributes"]["POSITION"]] for p in doc["meshes"][node["mesh"]]["primitives"]]
        lo, hi = np.min([a["min"] for a in acc], 0), np.max([a["max"] for a in acc], 0)
        local = rest[n] @ AXES3.T
        W = _gl(world0[n])
        world = local @ W[:3, :3].T + W[:3, 3]
        tol = 1e-3 + 1e-4 * float(np.abs(hi - lo).max())

        def fits(p):
            return np.allclose(p.min(0), lo, atol=tol) and np.allclose(p.max(0), hi, atol=tol)
        if fits(local):
            out[n] = "local"
        elif fits(world):
            out[n] = "world"
        else:
            raise AssembleError(f"scene.glb puts {n}'s vertices neither in its own space nor in the world")
    return out


def _rest_positions(mesh_dir):
    """A mesh dump's `position` [V, 3] (mesh_dump's mesh.json / mesh.bin)."""
    with open(Path(mesh_dir) / "mesh.json", encoding="utf-8") as fh:
        m = json.load(fh)
    a = m["arrays"]["position"]
    return np.fromfile(Path(mesh_dir) / "mesh.bin", a["dtype"], int(np.prod(a["shape"])),
                       offset=a["offset"]).reshape(a["shape"]).astype(float)


# ================================================================================================= the assembler
def assemble(scene_dir, parts, out_dir, *, project, borrow, base=None, maps=None, handed=None, meshes=None,
             rig_bin=None, remap=(), rows=True, clip=False, log=None):
    """Write the bake folder `out_dir` (module docstring). `parts`: part folders in the build's order; `base`: the scene
    file the parts were merged into (the scene stage's), for their names; `maps`: instead, each part's names in the
    scene ({kind: {part name: scene name}}, what `parts.merge` answered when the build merged it); `project`: a
    `mkmmd.project.Project` (or its folder): the clip, outputs and the cut's tables; `borrow`: a bake of the same
    scene by Blender, for what is not native yet; `handed`: {"meshes": [...], "materials": [...]} the stages made or
    changed after the parts (kind iii, taken from `borrow`; default: what `stage_work` finds); `meshes`: {object: mesh
    dump folder} of the meshes stages made (a by-frame mesh's base mesh); `rig_bin`: `mkr-rig` built with `bakerows`
    (default: beside the library `mkmmd.native.rig` loads); `remap`: [(old, new)] prefixes of a mesh cache's path;
    `rows`: run `mkr-rig bake` (else only the static folder `<out_dir>.static` is written); `clip`: with it, the clip
    stage's search (`mkr-rig bake --clip`: `clip.json` and `clip.reach.npz` beside `out_dir`, report["clip"]).
    `borrow` None is an AssembleError naming what is still borrowed (BORROWED). Returns the report."""
    from ..project import Project
    t_all = time.perf_counter()
    times = {}
    say = log or (lambda *a: None)
    proj = project if isinstance(project, Project) else Project.load(project)
    if borrow is None:
        raise AssembleError("a native bake still borrows from a Blender bake of the same scene: "
                            + "; ".join(BORROWED))
    out_dir, borrow = Path(out_dir), Path(borrow)
    t = time.perf_counter()
    S = _Scene(scene_dir)
    times["scene"] = time.perf_counter() - t

    # ---------------------------------------------------------------- the parts, under the scene's names (ii)
    t = time.perf_counter()
    if maps is None:
        _, maps, _, _ = NP.merge_all(base if base is not None else NP.empty(), [(p, None, None) for p in parts])
    caps = [_Part(p, m) for p, m in zip(parts, maps)]
    cap_mesh, mat_src, group_src, image_src, mesh_dirs = {}, {}, {}, {}, {}
    for c in caps:
        cap_mesh.update({n: (c, r) for n, r in c.meshes.items()})
        for k, v in c.materials.items():                # a material shared by name: the later builder's values win
            mat_src[k] = (c, v)
        for k, v in c.groups.items():
            group_src.setdefault(k, (c, v))
        for k, v in c.lit["images"].items():
            image_src.setdefault(k, (c, v))
        mesh_dirs.update(c.mesh_dirs)
    mesh_dirs.update({k: Path(v) for k, v in (meshes or {}).items()})
    missing = sorted(n for c in caps for n in c.objects if n not in S.objects)
    times["parts"] = time.perf_counter() - t

    with open(borrow / "bake.json", encoding="utf-8") as fh:
        B = json.load(fh)
    b_lit = {m["name"]: m for m in B["lit"]["meshes"]}
    b_mm = np.memmap(borrow / "lit.bin", np.uint8, "r")
    handed = handed if handed is not None else stage_work(S, caps)
    report = {"borrowed": {}, "native": {}, "notes": [], "missing_objects": missing, "handed": handed}

    # ---------------------------------------------------------------- the clip
    fps, frame0 = proj.fps, proj.frame0
    n = int(round(proj.duration * fps))
    frames = np.arange(frame0, frame0 + n, dtype=np.float64)
    outputs = [{"name": o.name, "size": list(o.size)} for o in proj.outputs]
    if not outputs:                       # bake.py falls back on the render resolution, which no scene file holds
        raise AssembleError("the project has no [[output]]: the render's resolution is not in the scene file")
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
    if any("mk_screen" in (o.get("custom") or {}) for o in scene_objs):
        raise AssembleError("screen type is not implemented natively (lit.screen)")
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
        if p.get("instance_type") == "COLLECTION" and p.get("instance_collection") or \
                any(m["type"] == "NODES" and m["props"].get("show_render") for m in o.get("modifiers", [])):
            raise AssembleError(f"object {o['name']!r}: instances are not implemented natively")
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
    for (kind_, name_, _), a in S.anim.items():
        if kind_ in ("node_groups", "worlds") and S.anim_paths((kind_, name_, None)):
            raise AssembleError(f"{kind_} {name_!r}: animated node values of a node group or world are not "
                                "implemented natively")
    chans = []                     # (material, node, socket record, io, path) of every keyed or driven socket
    cand = {**B["lit"]["materials"], **{k: d for k, (c, d) in mat_src.items()}}
    for m, d in cand.items():
        for node, s, io, path in _channels(S, "materials", m, d):
            chans.append((m, node, s, io, path))
    slots = []
    for m, node, s, io, path in chans:
        size = len(s["value"]) if isinstance(s["value"], list) else 1
        emb = "node_tree" if path in S.anim_paths(("materials", m, "node_tree")) else None
        for i in range(size):
            slots.append(("materials", m, path, i) + ((emb,) if emb else ()))
    vals = _values(scene_dir, S, frames, hide_names, sk_names, [o["name"] for o in meshes], slots)
    hpos = {nm: i for i, nm in enumerate(hide_names)}
    shows = {nm: ~vals["hide_render"][:, hpos[nm]] for nm in hide_names}
    world0 = {o["name"]: vals["objects"][0, i] for i, o in enumerate(meshes)} if meshes else {}
    times["evaluator"] = time.perf_counter() - t

    # ---------------------------------------------------------------- placeholders: bake.bin's order (Blender's)
    seq = iter(range(1, 1 << 40))

    def at():
        return next(seq)

    # ---------------------------------------------------------------- glb meshes, armatures, cameras, by-frame
    t = time.perf_counter()
    keep = [o for o in meshes if shows[o["name"]].any()]
    glb = borrow / "scene.glb"
    rest, b_spaces = {}, {e["name"]: e["vertices"] for e in B["nodes"]}
    for o in keep:
        if o["name"] in mesh_dirs:
            rest[o["name"]] = _rest_positions(mesh_dirs[o["name"]])
        elif o["name"] not in handed["meshes"]:
            raise AssembleError(f"mesh {o['name']!r}: no part holds its mesh and no stage hands it over")
    spaces = _vertex_spaces(glb, list(rest), rest, world0)
    for o in keep:                    # a stage's mesh: its rest vertices come with it (iii); the borrowed bake's for now
        if o["name"] not in rest and o["name"] in b_spaces:
            spaces[o["name"]] = b_spaces[o["name"]]
    report["borrowed"]["scene.glb"] = "Blender's glTF export (vii); vertex spaces read off it natively"
    times["glb spaces"] = time.perf_counter() - t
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

    def slots_of(o):
        """An object's material slots: a stage's own object's as the stage hands them over (the borrowed bake's for
        now); the part's capture (meshes); else the active material (a curve: the capture holds no slots of objects
        but meshes yet)."""
        if o["name"] in handed["meshes"] and o["name"] in b_slots:
            return list(b_slots[o["name"]])
        if o["name"] in cap_mesh:
            return list(cap_mesh[o["name"]][1]["materials"])
        am = o["props"].get("active_material")
        return [am["name"]] if am else [None]

    by_frame = []
    for o in flex:
        if shows[o["name"]].any():
            by_frame.append({"name": o["name"], "materials": slots_of(o), "geoms": [], "frames": [-1] * n})

    # ---------------------------------------------------------------- the lit meshes
    blob_dir = out_dir.with_name(out_dir.name + ".static")
    shutil.rmtree(blob_dir, ignore_errors=True)
    blob_dir.mkdir(parents=True)
    blob = _Blob(blob_dir / "lit.bin")
    lit_meshes, lit_mats = [], []

    def add_mats(names):
        for m in names:
            if m is not None and m not in lit_mats:
                lit_mats.append(m)
    shown_tracks = [(o, kind, arm, why) for o, kind, arm, why in tracks if always[o["name"]] or shows[o["name"]].any()]
    for o, *_ in shown_tracks:
        add_mats(slots_of(o) if o["name"] not in handed["meshes"] else b_lit[o["name"]]["materials"])
    flex_shown = [(o, why) for o, kind, arm, why in lflex if always[o["name"]] or shows[o["name"]].any()]
    for o, _ in flex_shown:
        add_mats(slots_of(o))
    t = time.perf_counter()
    for o, kind, arm, why in shown_tracks:
        nm = o["name"]
        base_rec = {"name": nm, "kind": kind, "materials": None, "visible": _visible(o),
                    "aspect": (o.get("custom") or {}).get("mk_aspect"), "object": _object_rec(o),
                    "object_attrs": {}, "instance": None, "shown": None, "matrix": None, "armature": None,
                    "dqs": False}
        if nm in handed["meshes"]:                                   # (iii): the stage's, borrowed for now
            r = _copy_record(blob, b_mm, b_lit[nm])
            report["borrowed"].setdefault("lit meshes (iii)", []).append(nm)
            rec = dict(r, shown=None, **{k: base_rec[k] for k in ("visible", "object", "aspect")})
        else:
            c, r = cap_mesh[nm]
            g = r["geom"]
            if r["kind"] != kind:
                raise AssembleError(f"lit mesh {nm!r}: {kind} in the scene, {r['kind']} in its part")
            if g is None:                                            # an empty mesh: bake_lit holds nothing of it
                continue
            if kind == "skinned" and "joints" not in g["attributes"]:   # _skin refused it (over 8 bones)
                left[nm] = (r["why"], nm)
                continue
            mm = c.bin
            nv = g["vertices"]
            attrs, tris = _copy_geom(blob, mm, g["attributes"], g["triangles"], nv)
            rec = dict(base_rec, materials=r["materials"], vertices=nv, attributes=attrs, triangles=tris,
                       slots=g["slots"], morphs=None, bend=None, by_frame=None)
            if kind == "skinned":
                rec["armature"] = arm
                _copy_skin(blob, mm, g["attributes"], nv, attrs)
            sk = S.shape_keys_of(o)
            if g.get("morphs") and sk:
                m = g["morphs"]
                v = vals["shape_keys"][sk["name"]]
                live = [j for j, i in enumerate(m["index"]) if np.any(v[:, i] != 0.0)]
                if live:
                    stride = nv * 12
                    runs = b"".join(_slice(mm, m["deltas"] + j * stride, stride) for j in live)
                    rec["morphs"] = {"names": [m["names"][j] for j in live], "deltas": blob.put_bytes(runs),
                                     "values": None}
            if kind == "skinned" or sk is not None:                  # it bends: the fit (v), borrowed for now
                if nm not in b_lit or b_lit[nm].get("bend") is None or b_lit[nm]["vertices"] != nv:
                    raise AssembleError(f"lit mesh {nm!r}: no bend fit to borrow")
                rec["bend"] = _copy_bend(blob, b_mm, b_lit[nm], nv, attrs)
                report["borrowed"].setdefault("bend fit (v)", []).append(nm)
            keys = r.get("object_reads") or []
            rec["object_attrs"] = {k: {"offset": 0, "frames": n} for k in keys}
            report["native"].setdefault("lit meshes (i, ii)", []).append(nm)
        rec["record"] = nm
        lit_meshes.append(rec)
    for o, why in flex_shown:
        nm = o["name"]
        mats = slots_of(o)
        lit_meshes.append({"name": nm, "kind": "by_frame", "materials": [m for i, m in enumerate(mats)
                                                                          if m not in mats[:i]] or [None],
                           "visible": _visible(o), "aspect": (o.get("custom") or {}).get("mk_aspect"),
                           "object": _object_rec(o), "object_attrs": {}, "instance": None, "shown": None,
                           "matrix": None, "armature": None, "dqs": False, "why": why, "vertices": None,
                           "attributes": None, "triangles": None, "slots": None, "morphs": None, "bend": None,
                           "by_frame": {"geoms": [], "frames": [-1] * n}, "record": nm})
    blob.close()
    times["lit.bin"] = time.perf_counter() - t

    # ---------------------------------------------------------------- materials, groups, images
    t = time.perf_counter()
    mat_docs = {}                                       # the records read for this bake: written into in place
    for m in lit_mats:
        if m in handed["materials"] or m not in mat_src:
            mat_docs[m] = dict(B["lit"]["materials"][m], anim=[])
            report["borrowed"].setdefault("materials (iii)", []).append(m)
        else:
            mat_docs[m] = mat_src[m][1]
    slot_at = {}
    for j, sl in enumerate(slots):
        slot_at.setdefault((sl[1], sl[2]), []).append(j)
    for m, node, s, io, path in chans:                  # a driven socket's value on the export frame (iv)
        if m not in mat_docs:
            continue
        v = [float(x) for x in vals["slots"][0, slot_at[(m, path)]]]
        for nd in mat_docs[m]["tree"]["nodes"]:
            if nd["name"] == node:
                for sock in nd["inputs" if io == "input" else "outputs"]:
                    if sock["identifier"] == s["identifier"]:
                        sock["value"] = v if isinstance(sock["value"], list) else v[0]
        mat_docs[m]["anim"].append({"node": node, "socket": s["identifier"], "io": io, "size": len(v), "offset": 0,
                                    "frames": n})
    all_groups = {k: v for k, (c, v) in group_src.items()}
    for k, v in B["lit"]["groups"].items():
        all_groups.setdefault(k, v)
    gs, ims, node_obs = _used(list(mat_docs.values()), all_groups)
    groups = {}
    for g in sorted(gs):
        if g in group_src:
            groups[g] = group_src[g][1]
        else:
            groups[g] = dict(B["lit"]["groups"][g], anim=[])
            report["borrowed"].setdefault("node groups (iii)", []).append(g)
    images = {}
    for i, name in enumerate(sorted(ims)):             # bake_lit._image's numbering: the bake's sorted images
        if name in image_src:
            c, r = image_src[name]
            folder = c.folder
        else:
            r, folder = B["lit"]["images"][name], borrow
            report["borrowed"].setdefault("images (iii)", []).append(name)
        r = dict(r)
        f = r["file"]
        if f and f.startswith("images/"):               # packed or generated: a file of the part's, renumbered
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "image"
            r["file"] = f"images/{i:03d}_{os.path.splitext(safe)[0]}{os.path.splitext(f)[1]}"
            _clone(folder / f, blob_dir / r["file"])
        images[name] = r
    times["materials"] = time.perf_counter() - t

    t = time.perf_counter()
    # ---------------------------------------------------------------- the look records
    look_mats = {}
    for o in looks:
        sl = [m for m in slots_of(o) if m is not None]
        look_mats[o["name"]] = sl + [m for m in dict.fromkeys(sl) if (_doc_of(m, mat_docs, mat_src, B) or {}).get(
            "settings", {}).get("use_nodes") and _doc_of(m, mat_docs, mat_src, B).get("tree") is not None]
    baked = {e["name"] for e in nodes} | {e["name"] for e in by_frame}
    objects = []
    for o in looks:
        nm = o["name"]
        kind, why = how[nm]
        rng = _ranges(shows[nm])
        if kind is not None and nm not in baked:
            kind, why = None, "never shows in the clip" if not rng else "not exported"
        colls, props = _record(S, o)
        node_docs = [_doc_of(m, mat_docs, mat_src, B) for m in dict.fromkeys(slots_of(o)) if m is not None]
        objects.append({"name": nm, "type": o["type"], "collections": colls, "props": props, "text": S.is_type(o),
                        "soft": _is_soft([d for d in node_docs if d and d["settings"].get("use_nodes")]),
                        "materials": look_mats[nm], "shadow": True, "baked": kind, **({"why": why} if why else {}),
                        "shows": rng})
    report["notes"].append("objects[].shadow: display.show_shadows is in neither the scene file nor a part: "
                           "Blender's default (True) written")
    wb_mats = {}
    wb_groups = dict(all_groups)
    wb_images = dict(images)
    for o in looks:
        for m in look_mats[o["name"]]:
            if m in wb_mats:
                continue
            d = _doc_of(m, mat_docs, mat_src, B)
            if d is None:
                raise AssembleError(f"material {m!r}: in no part and not handed over")
            _, ims2, _ = _used([d], wb_groups)
            for im in ims2:
                if im not in wb_images:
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
    points, points_error = {}, None
    from ..core import palette as PAL
    from ..core import transition as TR
    look = proj.data.get("look", {})
    try:
        pl = TR.plan(proj.data, fps, frame0, PAL.get(look.get("palette", "rose-pine-moon"), look.get("slots")))
        dem = TR.demands(pl) if TR.has_effects(pl) else {}
    except TR.TransitionError as e:
        dem, points_error = {}, str(e)
    shots_of = {}
    for f, items in dem.items():
        for it in items:
            if it["kind"] == "point" and 0 <= int(f) - frame0 < n:
                shots_of.setdefault(it["key"], (it["expr"], {}))[1][int(f) - frame0] = it["shot"]
    for key in sorted(shots_of):
        expr, sh = shots_of[key]
        runs = []
        for k in sorted(sh):
            if runs and runs[-1][1] == k and runs[-1][2] == sh[k]:
                runs[-1][1] = k + 1
            else:
                runs.append([k, k + 1, sh[k]])
        points[key] = {"expr": expr, "offset": at(), "frames": runs, "errors": []}
    lit_lights = []
    for o in lights:
        if not (always[o["name"]] or shows[o["name"]].any()):
            continue
        L = S.lights[o["data"]]["props"]
        lit_lights.append({"name": o["name"], "type": L["type"], "shape": L.get("shape") if L["type"] == "AREA" else None,
                           "use_shadow": L.get("use_shadow"), "visible": _visible(o),
                           "aspect": (o.get("custom") or {}).get("mk_aspect"),
                           "props": {k: v for k, v in L.items() if k not in ("name", "node_tree")},
                           "frames": n, "offset": at()})
        report["notes"].append(f"light {o['name']!r}: its props from the scene file's light record (unproven)")
    lit_cams = {c: {"type": S.cameras[ob[c]["data"]]["props"]["type"], "offset": at()} for c in cams}
    for m in mat_docs.values():
        for a in m["anim"]:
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
    for rec in lit_meshes:
        if rec["record"] not in look_names and rec["record"] not in records:
            colls, props = _record(S, ob[rec["record"]])
            records[rec["record"]] = {"collections": colls, "props": props}

    lit_doc = {"file": "lit.bin", **{k: B["lit"][k] for k in BORROWED_LIT if k in ("view", "film", "render", "eevee",
                                                                                     "world")},
               "lights": lit_lights, "materials": mat_docs, "groups": groups, "images": images, "cameras": lit_cams,
               "objects": node_objects, "meshes": lit_meshes, "left_out": left_out, "records": records,
               "screen": None, "points": points, "points_error": points_error, "render_settings": render_settings,
               "check": None}
    report["borrowed"]["scene-level captures (vi)"] = ["view_lut.bin", "looks_lut.bin", "lit.view", "lit.film",
                                                       "lit.render", "lit.eevee", "lit.world", "workbench", "looks.lut"]
    tint_recs = [{"object": h, "prop": p, "offset": at()} for h, p in tints]
    doc = {"version": 5, "fps": fps, "frame0": frame0, "frames": n, "duration": proj.duration, "glb": "scene.glb",
           "outputs": outputs, "cut": cut, "shots": shots, "freezes": freezes, "armatures": armatures,
           "nodes": nodes, "shown": [], "morphs": morphs, "cameras": cameras, "by_frame": by_frame,
           "objects": objects,
           "blocks": [{"name": b["name"], "why": why, "shows": _ranges(shows[b["name"]])} for b, why in blocks],
           "materials": wb_mats, "rings": {"table": ring_tab or None, "points": {}, "errors": {}},
           "workbench": B["workbench"], "screen": 0, "medium": S.scene_json("mk_medium", "[]"),
           "looks": {"tints": tint_recs, "lut": B["looks"]["lut"]}, "lit": lit_doc, "per_frame": []}
    times["records"] = time.perf_counter() - t
    t = time.perf_counter()
    with open(blob_dir / "bake.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False))   # one shot: C's encoder (json.dump streams in Python)
    open(blob_dir / "bake.bin", "wb").close()
    for f in BORROWED_FILES:
        _clone(borrow / f, blob_dir / f)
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
        report["rows"] = _rows(scene_dir, S, blob_dir, out_dir, mesh_dirs, remap, rig_bin, clip)
        if clip:
            report["clip"] = str(out_dir.parent / "clip.json")
        times["rows"] = time.perf_counter() - t
        shutil.rmtree(blob_dir, ignore_errors=True)
    times["total"] = time.perf_counter() - t_all
    report["times"] = {k: round(v, 3) for k, v in times.items()}
    say("native bake", report["times"])
    return report


def _doc_of(m, mat_docs, mat_src, B):
    if m in mat_docs:
        return mat_docs[m]
    if m in mat_src:
        return mat_src[m][1]
    return B["lit"]["materials"].get(m)


def _clone(src, dst):
    """A reflink copy where the filesystem has them, else a copy."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["cp", "--reflink=auto", str(src), str(dst)], capture_output=True)
    if r.returncode:
        shutil.copyfile(src, dst)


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


def _rows(scene_dir, S, static, out_dir, mesh_dirs, remap, rig_bin, clip=False):
    """`mkr-rig bake SCENE STATIC OUT`: the rows and by-frame meshes into `out_dir` beside the static files."""
    if rig_bin is None:
        from . import rig
        rig_bin = rig.library_path().parent / "mkr-rig"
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
        json.dump(doc, fh, ensure_ascii=False)
    cmd = [str(rig_bin), "bake", str(scene_dir), str(static), str(out_dir), "--bones", str(bones), "--meshes", str(md)]
    if clip:
        cmd.append("--clip")
    for a, b in remap:
        cmd += ["--remap", f"{a}={b}"]
    shutil.rmtree(out_dir, ignore_errors=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise AssembleError(f"mkr-rig bake failed: {r.stderr.strip() or r.stdout.strip()}")
    shutil.rmtree(work, ignore_errors=True)
    return r.stdout
