"""The bake's scene-level records from the scene file alone: `lit.view` (without its LUT), `lit.film`, `lit.render`,
`lit.eevee`, `lit.world` and `workbench`, as `mkmmd/blender/build/bake_lit.py` and `bake.py` write them from Blender's
values (docs/native_build.md, "The scene file": the scene's `render`, `view_settings`, `display_settings`, `eevee`,
`display`, `studio_light` and the file's `worlds`).

    rec = records(scene_doc)     # scene.json parsed: {view, film, render, eevee, world, workbench}

The scene file keeps every value generically (datablocks as `{"id_type", "name"}`, arrays flattened, non-finite
floats as strings, nested structs deeper than the bake reads them); the bake's `_props` keeps them as Blender's
Python gives them (datablocks by name, arrays in their shape, collections and colour ramps, curve mappings, nodes and
node trees left out, nested structs to a depth of 1). The conversion reads each value's RNA type off the RNA table
(`rna_defaults.json`, `mkmmd/blender/rna_dump.py`): a struct or property the table lacks is an error naming it.
`view` lacks `lut`, `zero` and `floor` (the LUT part's) and `spans` (keyed looks: the evaluator's); `world` has
`anim: []` (keyed sockets: the evaluator's)."""

import functools
import json
import math
import os
import re

import numpy as np

# Pointers the bake's `_props` leaves out at any depth (they have records of their own).
LEFT_OUT = ("ColorRamp", "CurveMapping", "Node", "NodeSocket", "NodeTree", "AnimData")
# A world's own settings that only the viewport reads while it draws with nodes (bake_lit.VIEWPORT_ONLY).
VIEWPORT_ONLY = ("color",)
WORLD_SKIP = {"node_tree", "preview", "cycles", "cycles_visibility", "light_settings", "mist_settings"}
VISIBILITY = ("camera", "diffuse", "glossy", "transmission", "shadow", "scatter")
_PATH = re.compile(r'^(?:node_tree\.)?nodes\["((?:[^"\\]|\\.)*)"\]\.(inputs|outputs)\[(\d+|"(?:[^"\\]|\\.)*")\]'
                   r'\.default_value$')
NONFINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


class SettingsError(Exception):
    pass


@functools.lru_cache(maxsize=1)
def schemas():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rna_defaults.json"), encoding="utf-8") as f:
        return json.load(f)["schemas"]


def _props_of(struct):
    s = schemas().get(struct)
    if s is None:
        raise SettingsError(f"RNA struct {struct!r} is not in rna_defaults.json (mkmmd/blender/rna_dump.py)")
    return s["props"]


def _is_a(struct, names):
    seen = set()
    while struct is not None and struct not in seen:
        if struct in names:
            return True
        seen.add(struct)
        s = schemas().get(struct)
        struct = s["base"] if s is not None else None
    return False


def _float(x):
    return NONFINITE[x] if isinstance(x, str) else float(x)


def _shape(vals, dims):
    if len(dims) <= 1:
        return vals
    step = len(vals) // dims[0]
    return [_shape(vals[i * step:(i + 1) * step], dims[1:]) for i in range(dims[0])]


def _val(v, p):
    """A generic value as bake_lit._val gives Blender's."""
    if v is None:
        return None
    t = p["type"]
    if isinstance(v, list) and t in ("FLOAT", "INT", "BOOLEAN"):
        vals = [_float(x) for x in v] if t == "FLOAT" else v
        return _shape(vals, p.get("dims") or [len(vals)])
    if t == "FLOAT":
        return _float(v)
    return v


def props(gen, struct, skip=(), depth=1):
    """bake_lit._props(obj, skip, depth) of the struct `struct` whose generic record is `gen`."""
    P = _props_of(struct)
    out = {}
    for k, v in gen.items():
        if k in skip or k in ("rna_type", "_unreadable"):
            continue
        p = P.get(k)
        if p is None:
            raise SettingsError(f"{struct}.{k} is not in rna_defaults.json")
        t = p["type"]
        if t == "COLLECTION":
            continue
        if t == "POINTER":
            if v is None or p.get("id"):
                out[k] = None if v is None else v["name"]
            elif depth > 0 and not _is_a(p["fixed_type"], LEFT_OUT):
                out[k] = props(v, p["fixed_type"], depth=depth - 1)
            continue
        out[k] = _val(v, p)
    return out


def _f32(x):
    return float(np.float32(x))


def view(scene):
    """`lit.view` without its LUT (`lut`, `zero`, `floor`): bake_lit.view_settings and view."""
    rs = scene["render"]
    ims = rs["image_settings"]
    override = ims.get("color_management", "FOLLOW_SCENE") == "OVERRIDE"
    vs, ds = (ims["view_settings"], ims["display_settings"]) if override else (scene["view_settings"],
                                                                               scene["display_settings"])
    look, exposure, gamma = vs["look"], _float(vs["exposure"]), _float(vs["gamma"])
    if not override:
        base = json.loads((scene.get("custom") or {}).get("mk_look_spans") or "{}").get("base")
        if base:                                   # written into the view settings for the capture: stored in 32 bits
            look, exposure, gamma = base["look"], _f32(base["exposure"]), _f32(base["gamma"])
    return {"transform": vs["view_transform"], "look": look, "exposure": exposure, "gamma": gamma,
            "curve": vs["use_curve_mapping"], "display": ds["display_device"],
            "dither": _float(rs["dither_intensity"]), "override": override}


def _anim_paths(doc, collection, name, embedded):
    """bake_lit._anim_paths of one owner: the data paths of its action, its top-level NLA strips' actions and its
    drivers."""
    out = set()
    actions = {a["name"]: a for a in doc["actions"]}
    for ad in doc["anim"]:
        o = ad["owner"]
        if (o["collection"], o["name"], o["embedded"]) != (collection, name, embedded):
            continue
        acts = [ad["action"]] + [s["action"] for t in ad["nla_tracks"] for s in t["strips"]]
        for a in acts:
            if a is not None:
                out.update(doc["fcurves"][i]["data_path"] for i in actions[a]["fcurves"])
        out.update(doc["fcurves"][d["fcurve"]]["data_path"] for d in ad["drivers"])
    return out


def world(doc):
    """`lit.world` of the scene's world (None without one), with `anim: []`; also its node groups' records and the
    images and objects its graph names: (record, groups, images, objects)."""
    name = doc["scene"].get("world")
    if name is None:
        return None, {}, [], []
    w = next((x for x in doc.get("worlds", []) if x["name"] == name), None)
    if w is None:
        raise SettingsError(f"the scene's world {name!r} is not in the scene file (dumped before worlds were)")
    id_props = set(_props_of("ID"))
    gen = w["props"]
    nodes = bool(w["use_nodes"])
    keyed = set()
    for p in _anim_paths(doc, "worlds", name, None):
        if p.startswith("["):
            continue
        if p.startswith("node_tree."):
            if nodes and not _PATH.match(p):
                keyed.add(p)
        elif not nodes or p.split("[")[0] not in VIEWPORT_ONLY:
            keyed.add(p)
    if nodes:
        keyed.update(p for p in _anim_paths(doc, "worlds", name, "node_tree")
                     if not p.startswith("[") and not _PATH.match(p))
    rec = {"name": name, "use_nodes": w["use_nodes"], "color": [_float(x) for x in w["color"]],
           "props": props(gen, "World", skip=id_props | {"animation_data"} | WORLD_SKIP),
           "visibility": {k: gen["cycles_visibility"][k] for k in VISIBILITY},
           "tree": w["tree"] if nodes else None, "anim": [], "keyed": sorted(keyed)}
    return rec, w.get("groups", {}), w.get("images", []), w.get("objects", [])


def workbench(scene):
    """bake._workbench: the studio light of the scene's shading, its ambient and rotation, back-face culling."""
    sh = scene["display"]["shading"]
    sl = scene.get("studio_light")
    lights = [{"use": bool(L["use"]), "direction": [round(_float(v), 6) for v in L["direction"]],
               "diffuse": [round(_float(v), 6) for v in L["diffuse_color"]], "wrap": round(_float(L["smooth"]), 6)}
              for L in (sl["solid_lights"] if sl is not None else [])]
    return {"studio": sh["studio_light"], "lights": lights,
            "ambient": [round(_float(v), 6) for v in sl["light_ambient"]] if sl is not None else [1.0, 1.0, 1.0],
            "rotate_z": round(_float(sh["studiolight_rotate_z"]), 6), "cull": bool(sh["show_backface_culling"])}


def records(doc):
    """The six scene-level records of a scene file's `doc` (scene.json parsed); `world_groups`, `world_images`,
    `world_objects`: what the world's graph uses (the bake's `lit.groups` records; images and objects by name)."""
    scene = doc["scene"]
    missing = [k for k in ("render", "view_settings", "display_settings", "eevee", "display") if k not in scene]
    if missing:
        raise SettingsError(f"the scene file has no scene settings {missing} (dumped before they were)")
    rs = scene["render"]
    w, groups, images, objects = world(doc)
    return {"view": view(scene),
            "film": {"filter_size": _float(rs["filter_size"]), "transparent": rs["film_transparent"]},
            "render": props(rs, "RenderSettings", skip={"filepath"}),
            "eevee": props(scene["eevee"], "SceneEEVEE"),
            "world": w, "world_groups": groups, "world_images": images, "world_objects": objects,
            "workbench": workbench(scene)}
