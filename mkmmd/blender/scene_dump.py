"""A saved scene as the native evaluator reads it (docs/native_build.md, "The scene file").

    bl -b SCENE.blend --python mkmmd/blender/scene_dump.py -- OUTDIR

or, inside Blender, `scene_dump.dump(OUTDIR)`. OUTDIR gets `scene.json` (the structure) and the raw little-endian
arrays it names in `arrays`, each with its file, dtype and shape:

- `key_frame.f32`, `key_value.f32` `[N]` and `key_interp.u8` `[N]`: every F-curve's keys (actions, NLA strips' own
  curves, drivers), a curve's keys at `keys: [start, count]` of its entry in `fcurves`; the interpolation codes are
  Blender's own (`enums.interpolation`);
- `key_ext.f32` `[M, 7]` (handle left x, y, handle right x, y, back, amplitude, period) and `key_ext.u8` `[M, 3]`
  (handle left type, handle right type, easing): only for a curve that has a key neither constant nor linear, from
  its `ext` start, one row a key.

Everything else is JSON. Constraints, modifiers, F-curve modifiers, cameras, lights, curves' settings and objects'
settings are walked generically (`bl_rna.properties`): every boolean, integer, float, string and enum, arrays
flattened (a matrix row-major), a datablock as `{"id_type", "name"}`, a nested settings struct (a camera's depth of
field) as an object of its own properties. Floats that are not finite are the strings "inf", "-inf", "nan".
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np

FORMAT = 1

# Not settings of the thing: the datablock's bookkeeping, and what is dumped on its own (animation data).
SKIP = {
    "rna_type",
    "animation_data",
    "original",
    "override_library",
    "library",
    "library_weak_reference",
    "preview",
    "asset_data",
    "users",
    "use_fake_user",
    "use_extra_user",
    "is_embedded_data",
    "is_missing",
    "is_runtime_data",
    "tag",
    "is_evaluated",
    "is_library_indirect",
    "name_full",
    "session_uid",
    "id_type",
    "show_expanded",
}
# Collections of settings walked into (an Armature constraint's targets, an envelope's control points, a falloff
# curve's maps and their points); other collections are dumped on their own or are geometry.
COLLECTIONS = {"targets", "control_points", "curves", "points"}

# Datablock collections that can carry animation data, and the node trees embedded in datablocks.
ANIMATED = [
    "objects",
    "meshes",
    "curves",
    "armatures",
    "cameras",
    "lights",
    "shape_keys",
    "materials",
    "node_groups",
    "worlds",
    "scenes",
    "textures",
    "particles",
    "lattices",
    "metaballs",
    "speakers",
    "grease_pencils",
    "volumes",
    "pointclouds",
    "hair_curves",
    "cache_files",
    "linestyles",
    "lightprobes",
    "movieclips",
    "masks",
]
EMBEDDED = ["materials", "worlds", "lights", "scenes", "textures", "linestyles"]

BONE_FIELDS = [
    "head",
    "tail",
    "head_local",
    "tail_local",
    "length",
    "matrix",
    "matrix_local",
    "use_connect",
    "use_inherit_rotation",
    "inherit_scale",
    "use_local_location",
    "use_relative_parent",
    "use_deform",
    "use_envelope_multiply",
    "bbone_segments",
    "hide",
]
POSE_BONE_FIELDS = [
    "rotation_mode",
    "location",
    "rotation_quaternion",
    "rotation_euler",
    "rotation_axis_angle",
    "scale",
    "lock_ik_x",
    "lock_ik_y",
    "lock_ik_z",
    "use_ik_limit_x",
    "use_ik_limit_y",
    "use_ik_limit_z",
    "ik_min_x",
    "ik_max_x",
    "ik_min_y",
    "ik_max_y",
    "ik_min_z",
    "ik_max_z",
    "ik_stiffness_x",
    "ik_stiffness_y",
    "ik_stiffness_z",
    "ik_stretch",
    "use_ik_rotation_control",
    "use_ik_linear_control",
    "ik_rotation_weight",
    "ik_linear_weight",
]
OBJECT_FIELDS = [
    "rotation_mode",
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
    "delta_location",
    "delta_rotation_euler",
    "delta_rotation_quaternion",
    "delta_scale",
    "matrix_parent_inverse",
    "matrix_world",
    "hide_render",
    "hide_viewport",
]
STRIP_FIELDS = [
    "name",
    "type",
    "frame_start",
    "frame_end",
    "action_frame_start",
    "action_frame_end",
    "scale",
    "repeat",
    "blend_type",
    "extrapolation",
    "blend_in",
    "blend_out",
    "use_auto_blend",
    "influence",
    "use_animated_influence",
    "strip_time",
    "use_animated_time",
    "use_animated_time_cyclic",
    "use_reverse",
    "mute",
    "use_sync_length",
]


def num(x):
    x = float(x)
    if math.isfinite(x):
        return x
    return "nan" if x != x else ("inf" if x > 0 else "-inf")


def flat(v, out):
    for e in v:
        if isinstance(e, (bool, int, float, str)):
            out.append(e)
        else:
            flat(e, out)
    return out


def plain(v):
    """A value read from Blender (a property, an ID property, a resolved path) as JSON."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return num(v)
    if isinstance(v, str):
        return v
    if v is None:
        return None
    if isinstance(v, bpy.types.ID):
        return idref(v)
    if hasattr(v, "to_dict"):
        return {k: plain(x) for k, x in v.to_dict().items()}
    if hasattr(v, "to_list"):
        return [plain(x) for x in v.to_list()]
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    try:
        return [num(x) if isinstance(x, float) else x for x in flat(v, [])]
    except TypeError:
        return repr(v)


def idref(v):
    if v is None:
        return None
    r = {"id_type": v.id_type, "name": v.name}
    if v.library is not None:
        r["library"] = v.library.filepath
    return r


def name(v):
    return None if v is None else v.name


def simple(p, v):
    t = p.type
    if t == "ENUM":
        return sorted(v) if p.is_enum_flag else v
    if t == "STRING":
        return v
    if hasattr(v, "__len__"):
        vals = flat(v, [])
        if t == "FLOAT":
            return [num(x) for x in vals]
        if t == "INT":
            return [int(x) for x in vals]
        return [bool(x) for x in vals]
    if t == "FLOAT":
        return num(v)
    if t == "INT":
        return int(v)
    return bool(v)


def generic(s, skip=(), depth=2):
    """Every property of `s` with a simple value (see the module's doc); nested structs to `depth`."""
    out = {}
    for p in s.bl_rna.properties:
        k = p.identifier
        if k in SKIP or k in skip:
            continue
        try:
            v = getattr(s, k)
        except Exception:  # a property Blender cannot read here: named, not dropped
            out.setdefault("_unreadable", []).append(k)
            continue
        if p.type == "POINTER":
            if v is None:
                out[k] = None
            elif isinstance(v, bpy.types.ID):
                out[k] = idref(v)
            elif depth > 0:
                out[k] = generic(v, depth=depth - 1)
        elif p.type == "COLLECTION":
            if k in COLLECTIONS and depth > 0 and len(v) <= 4096:
                items = list(v)
                if items and isinstance(items[0], bpy.types.ID):
                    out[k] = [idref(x) for x in items]
                else:
                    out[k] = [generic(x, depth=depth - 1) for x in items]
        else:
            out[k] = simple(p, v)
    return out


def fields(s, names):
    props = s.bl_rna.properties
    return {k: simple(props[k], getattr(s, k)) for k in names}


def _bake_lit():
    """mkmmd's bake_lit (its `graph` is the one format of a node graph: the bake's and the parts'), importable in a
    build; a dump run as a script puts the repository holding this file on the path."""
    try:
        from mkmmd.blender.build import bake_lit
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from mkmmd.blender.build import bake_lit
    return bake_lit


def settings(scene):
    """The scene's render, colour management, EEVEE, viewport shading and unit settings (generic: every value, nested
    structs within), and the preferences' studio light its shading names (what Workbench draws with)."""
    return {
        "render": generic(scene.render, depth=5),
        "view_settings": generic(scene.view_settings, depth=3),
        "display_settings": generic(scene.display_settings),
        "sequencer_colorspace_settings": generic(scene.sequencer_colorspace_settings),
        "eevee": generic(scene.eevee, depth=2),
        "display": generic(scene.display, depth=2),
        "studio_light": studio_light(scene.display.shading.studio_light),
        "unit_settings": generic(scene.unit_settings),
    }


def studio_light(name):
    """The preferences' studio light `name` (None when Blender has none of that name): its solid lights and ambient."""
    sl = bpy.context.preferences.studio_lights.get(name)
    if sl is None:
        return None
    return {
        "name": name,
        "type": sl.type,
        "light_ambient": [num(x) for x in sl.light_ambient],
        "solid_lights": [generic(L) for L in sl.solid_lights],
    }


def world(w):
    """A world: every value (generic), its node graph in bake_lit's GRAPH format (None without nodes) and what the
    graph uses: the node groups' records (`interface`, `tree`, as the bake's `groups`), images and objects by name."""
    BL = _bake_lit()
    used = {"groups": set(), "images": set(), "objects": set()}
    tree = BL.graph(w.node_tree, used) if w.use_nodes and w.node_tree is not None else None
    groups, todo = {}, sorted(used["groups"])
    while todo:
        g = todo.pop()
        if g in groups:
            continue
        ng = bpy.data.node_groups[g]
        groups[g] = {"interface": BL._interface(ng), "tree": BL.graph(ng, used)}
        todo.extend(sorted(used["groups"] - set(groups)))
    return {
        "name": w.name,
        "use_nodes": w.use_nodes,
        "color": [num(x) for x in w.color],
        "props": generic(w, skip={"node_tree"}),
        "tree": tree,
        "groups": groups,
        "images": sorted(used["images"]),
        "objects": sorted(used["objects"]),
        **custom(w),
    }


def rigidbody_world(w):
    """A scene's rigid body world (None without one): the evaluator refuses an enabled one."""
    if w is None:
        return None
    return {
        "enabled": w.enabled,
        "collection": name(w.collection),
        "objects": len(w.collection.objects) if w.collection is not None else 0,
        "frame_start": w.point_cache.frame_start,
        "frame_end": w.point_cache.frame_end,
        "props": generic(w, depth=1),
    }


def custom(s):
    """ID properties (`s["name"]`), which F-curves and drivers can read and key; from their UI data the hard ranges a
    write to a numeric one clamps to (`custom_ranges`: `[min, max]` by name) and their defaults, which the NLA takes
    for a channel nothing plays (`custom_defaults`: value by name, a scalar or an array)."""
    try:
        keys = list(s.keys())
    except TypeError:
        return {"custom": {}, "custom_ranges": {}, "custom_defaults": {}}
    rna = s.bl_rna.properties
    values, ranges, defaults = {}, {}, {}
    for k in keys:
        # An add-on's registered property is stored as an ID property of its name: skip those only (`is_runtime`); a
        # custom property may well be named like a built-in one (`["color"]` beside `color`).
        if k == "_RNA_UI" or (k in rna and rna[k].is_runtime):
            continue
        v = s[k]
        values[k] = plain(v)
        if isinstance(v, bpy.types.ID) or hasattr(v, "to_dict"):  # a datablock or a group: no UI data
            continue
        try:
            ui = s.id_properties_ui(k).as_dict()
        except TypeError:  # a type without UI data
            continue
        if "default" in ui:
            defaults[k] = plain(ui["default"])
        numeric = (isinstance(v, (int, float)) and not isinstance(v, bool)) or getattr(v, "typecode", None) in ("i", "d", "f")
        if numeric and "min" in ui and "max" in ui:
            ranges[k] = [plain(ui["min"]), plain(ui["max"])]
    return {"custom": values, "custom_ranges": ranges, "custom_defaults": defaults}


def value_kind(owner, fc):
    """`float`, `other` (an integer, boolean or enum) or None (the path does not resolve on `owner`)."""
    if owner is None:
        return None
    try:
        v = owner.path_resolve(fc.data_path)
        if not isinstance(v, (bool, int, float, str)):
            v = v[fc.array_index]
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return None
    if isinstance(v, float):
        return "float"
    return "other" if isinstance(v, (bool, int, str)) else None


# Where in a segment the discrete / integer flags are probed (not round fractions: a linear segment between integers
# must not land on integers by chance).
PROBES = (0.37, 0.71, 0.5317)


def value_flags(fc, kind, frames, values, ip):
    """An F-curve's DISCRETE_VALUES / INTEGER_VALUES flags (not in RNA), as `FCurve.evaluate` shows them: on the first
    segment whose keys differ and whose left key is not constant, discrete = the probes all hold the left key's value,
    integer = discrete or the probes are all integral. None where they make no difference or the type is unknown."""
    if kind is None:
        return None, None
    if kind == "float":  # keyframe_insert sets them only on integer, boolean and enum properties
        return False, False
    seg = np.flatnonzero((values[:-1] != values[1:]) & (ip[:-1] != 0))
    if not len(seg):
        return None, None
    i = int(seg[0])
    f0, f1, left = float(frames[i]), float(frames[i + 1]), float(values[i])
    probes = [fc.evaluate(f0 + t * (f1 - f0)) for t in PROBES]
    discrete = all(v == left for v in probes)
    return discrete, discrete or all(float(v).is_integer() for v in probes)

def enum_codes(struct, prop):
    return {e.identifier: e.value for e in struct.bl_rna.properties[prop].enum_items}


class Keys:
    """Every F-curve's keys, streamed into the key files; the F-curve table they index."""

    def __init__(self, out):
        self.out = out
        self.files = {
            n: open(os.path.join(out, n), "wb")
            for n in ("key_frame.f32", "key_value.f32", "key_interp.u8", "key_ext.f32", "key_ext.u8")
        }
        self.n = 0
        self.m = 0
        self.fcurves = []

    def write(self, file, a):
        self.files[file].write(np.ascontiguousarray(a).tobytes())

    def fcurve(self, fc, owner):
        """Adds `fc`, a curve of `owner` (the datablock or struct its path resolves on; None: unknown)."""
        kp = fc.keyframe_points
        n = len(kp)
        sampled = n == 0 and len(fc.sampled_points) > 0
        if sampled:  # baked samples: linear between them
            co = np.array([p.co[:] for p in fc.sampled_points], np.float32).reshape(-1)
            n = len(co) // 2
            ip = np.full(n, enum_codes(bpy.types.Keyframe, "interpolation")["LINEAR"], np.uint8)
        else:
            co = np.empty(2 * n, np.float32)
            kp.foreach_get("co", co)
            ip = np.empty(n, np.uint8)
            kp.foreach_get("interpolation", ip)
        self.write("key_frame.f32", co[0::2])
        self.write("key_value.f32", co[1::2])
        self.write("key_interp.u8", ip)
        discrete, integer = value_flags(fc, value_kind(owner, fc), co[0::2], co[1::2], ip)
        ext = None
        if not sampled and n and (ip > 1).any():
            ext = self.m
            f = np.empty((n, 7), np.float32)
            u = np.empty((n, 3), np.uint8)
            h = np.empty(2 * n, np.float32)
            kp.foreach_get("handle_left", h)
            f[:, 0:2] = h.reshape(n, 2)
            kp.foreach_get("handle_right", h)
            f[:, 2:4] = h.reshape(n, 2)
            for col, attr in ((4, "back"), (5, "amplitude"), (6, "period")):
                a = np.empty(n, np.float32)
                kp.foreach_get(attr, a)
                f[:, col] = a
            for col, attr in ((0, "handle_left_type"), (1, "handle_right_type"), (2, "easing")):
                a = np.empty(n, np.uint8)
                kp.foreach_get(attr, a)
                u[:, col] = a
            self.write("key_ext.f32", f)
            self.write("key_ext.u8", u)
            self.m += n
        self.fcurves.append(
            {
                "data_path": fc.data_path,
                "array_index": fc.array_index,
                "extrapolation": fc.extrapolation,
                "mute": fc.mute,
                "group": name(fc.group),
                "auto_smoothing": fc.auto_smoothing,
                "sampled": sampled,
                "keys": [self.n, n],
                "ext": ext,
                "modifiers": [generic(m, depth=3) for m in fc.modifiers],
                "discrete": discrete,
                "integer": integer,
            }
        )
        self.n += n
        return len(self.fcurves) - 1

    def close(self):
        for f in self.files.values():
            f.close()
        return {
            "key_frame": {"file": "key_frame.f32", "dtype": "float32", "shape": [self.n]},
            "key_value": {"file": "key_value.f32", "dtype": "float32", "shape": [self.n]},
            "key_interp": {"file": "key_interp.u8", "dtype": "uint8", "shape": [self.n]},
            "key_ext_f32": {
                "file": "key_ext.f32",
                "dtype": "float32",
                "shape": [self.m, 7],
                "columns": ["handle_left_x", "handle_left_y", "handle_right_x", "handle_right_y", "back", "amplitude", "period"],
            },
            "key_ext_u8": {
                "file": "key_ext.u8",
                "dtype": "uint8",
                "shape": [self.m, 3],
                "columns": ["handle_left_type", "handle_right_type", "easing"],
            },
        }


def constraint(c):
    return {
        "type": c.type,
        "name": c.name,
        "mute": c.mute,
        "influence": num(c.influence),
        "target": name(getattr(c, "target", None)),
        "subtarget": getattr(c, "subtarget", ""),
        "props": generic(c),
    }


def bone_collections(a):
    """An armature's bone collections (all of them, parents first as Blender lists them): visibility (its own, solo and
    as its parents leave it) and its bones by name; what draws, and what an armature object's bounds count."""
    return [
        {
            "name": c.name,
            "parent": name(c.parent),
            "is_visible": c.is_visible,
            "is_solo": c.is_solo,
            "is_visible_effectively": c.is_visible_effectively,
            "bones": [b.name for b in c.bones],
        }
        for c in a.collections_all
    ]


def modifier(m):
    # its ID properties: a Geometry Nodes modifier's inputs (`m["Socket_2"]`)
    d = {"type": m.type, "name": m.name, "props": generic(m, depth=3), **custom(m)}
    if m.type == "MESH_CACHE":
        d["file"] = bpy.path.abspath(m.filepath)
    return d


def strip(s, keys):
    d = fields(s, STRIP_FIELDS)
    d["action"] = name(s.action)
    d["fcurves"] = [keys.fcurve(fc, s) for fc in s.fcurves]
    d["modifiers"] = [generic(m, depth=3) for m in s.modifiers]
    d["strips"] = [strip(x, keys) for x in s.strips]
    d["props"] = generic(s, skip={"action"})
    return d


def target(t, var_type):
    d = generic(t)
    d["value"] = None
    if var_type == "SINGLE_PROP" and t.id is not None and t.data_path:
        try:
            d["value"] = plain(t.id.path_resolve(t.data_path))
        except (ValueError, TypeError):
            d["value"] = None
    return d


def driver(fc, keys, idb):
    dr = fc.driver
    return {
        "fcurve": keys.fcurve(fc, idb),
        "type": dr.type,
        "expression": dr.expression,
        "use_self": dr.use_self,
        "is_valid": dr.is_valid,
        "is_simple_expression": dr.is_simple_expression,
        "variables": [
            {"name": v.name, "type": v.type, "targets": [target(t, v.type) for t in v.targets]}
            for v in dr.variables
        ],
    }


def anim(owner, idb, keys):
    ad = idb.animation_data
    if ad is None:
        return None
    return {
        "owner": owner,
        "action": name(ad.action),
        "action_blend_type": ad.action_blend_type,
        "action_extrapolation": ad.action_extrapolation,
        "action_influence": num(ad.action_influence),
        "use_nla": ad.use_nla,
        "use_tweak_mode": ad.use_tweak_mode,
        "nla_tracks": [
            {"name": t.name, "mute": t.mute, "is_solo": t.is_solo, "strips": [strip(s, keys) for s in t.strips]}
            for t in ad.nla_tracks
        ],
        "drivers": [driver(fc, keys, idb) for fc in ad.drivers],
    }


def bone(b):
    d = {"name": b.name, "parent": name(b.parent)}
    d.update(fields(b, BONE_FIELDS))
    d.update(custom(b))
    return d


def pose_bone(pb):
    d = {"name": pb.name}
    d.update(fields(pb, POSE_BONE_FIELDS))
    d["constraints"] = [constraint(c) for c in pb.constraints]
    d.update(custom(pb))
    mb = getattr(pb, "mmd_bone", None)  # mmd_tools' PMX data (its Japanese name...), where the add-on is enabled
    if mb is not None:
        d["mmd_bone"] = generic(mb, depth=0)
    return d


def obj(o, in_scene):
    d = {
        "name": o.name,
        "type": o.type,
        "data": name(o.data),
        "parent": name(o.parent),
        "parent_type": o.parent_type,
        "parent_bone": o.parent_bone,
        "parent_vertices": list(o.parent_vertices),
        "in_scene": o.name in in_scene,
        "collections": [c.name for c in o.users_collection],
        # its material slots: where each takes its material from (`OBJECT` or `DATA`) and the material's name
        "material_slots": [{"link": s.link, "material": name(s.material)} for s in o.material_slots],
    }
    d.update(fields(o, OBJECT_FIELDS))
    d["constraints"] = [constraint(c) for c in o.constraints]
    d["modifiers"] = [modifier(m) for m in o.modifiers]
    d["pose"] = None
    if o.type == "ARMATURE" and o.pose is not None:
        d["pose"] = {
            "ik_solver": o.pose.ik_solver,
            "ik_param": generic(o.pose.ik_param) if o.pose.ik_param is not None else None,
            "bones": [pose_bone(pb) for pb in o.pose.bones],
        }
    d.update(custom(o))
    d["props"] = generic(o, depth=0)
    return d


def spline(sp):
    return {
        "type": sp.type,
        "props": generic(sp, skip={"points", "bezier_points"}),
        "points": [
            {"co": list(p.co), "radius": p.radius, "tilt": p.tilt, "weight": p.weight_softbody} for p in sp.points
        ],
        "bezier_points": [
            {
                "co": list(p.co),
                "handle_left": list(p.handle_left),
                "handle_right": list(p.handle_right),
                "handle_left_type": p.handle_left_type,
                "handle_right_type": p.handle_right_type,
                "radius": p.radius,
                "tilt": p.tilt,
                "weight": p.weight_softbody,
            }
            for p in sp.bezier_points
        ],
    }


def shape_keys(k):
    return {
        "name": k.name,
        "user": idref(k.user),
        "use_relative": k.use_relative,
        "reference_key": name(k.reference_key),
        "eval_time": num(k.eval_time),
        "blocks": [
            {
                "name": b.name,
                "value": num(b.value),
                "slider_min": num(b.slider_min),
                "slider_max": num(b.slider_max),
                "relative_key": name(b.relative_key),
                "mute": b.mute,
                "interpolation": b.interpolation,
                "vertex_group": b.vertex_group,
                "frame": num(b.frame),
            }
            for b in k.key_blocks
        ],
        **custom(k),
    }


def layer_collections(lc, out):
    out[lc.name] = {
        "exclude": lc.exclude,
        "hide_viewport": lc.hide_viewport,
        "holdout": lc.holdout,
        "indirect_only": lc.indirect_only,
    }
    for c in lc.children:
        layer_collections(c, out)
    return out


def check_unique(kind, names):
    seen, dup = set(), set()
    for n in names:
        (dup if n in seen else seen).add(n)
    if dup:
        raise RuntimeError(f"{kind}: names not unique (linked datablocks?): {sorted(dup)[:10]}")


def dump(out):
    """Write the scene file of the open file's scene to `out`; returns `scene.json`'s path."""
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    scene = bpy.context.scene
    for coll in ("objects", "actions", "armatures", "shape_keys", "curves", "cameras", "meshes"):
        check_unique(coll, [x.name for x in getattr(bpy.data, coll)])
    keys = Keys(out)
    in_scene = {o.name for o in scene.objects}
    doc = {
        "format": FORMAT,
        "blender": bpy.app.version_string,
        "file": bpy.data.filepath,
        "enums": {
            "interpolation": enum_codes(bpy.types.Keyframe, "interpolation"),
            "easing": enum_codes(bpy.types.Keyframe, "easing"),
            "handle_type": enum_codes(bpy.types.Keyframe, "handle_left_type"),
        },
        "scene": {
            "name": scene.name,
            "frame_start": scene.frame_start,
            "frame_end": scene.frame_end,
            "frame_step": scene.frame_step,
            "frame_current": scene.frame_current,
            "fps": scene.render.fps,
            "fps_base": num(scene.render.fps_base),
            "frame_map_old": scene.render.frame_map_old,
            "frame_map_new": scene.render.frame_map_new,
            "use_preview_range": scene.use_preview_range,
            "frame_preview_start": scene.frame_preview_start,
            "frame_preview_end": scene.frame_preview_end,
            "camera": name(scene.camera),
            "world": name(scene.world),
            "markers": [{"name": m.name, "frame": m.frame, "camera": name(m.camera)} for m in scene.timeline_markers],
            **custom(scene),
            "other_scenes": [s.name for s in bpy.data.scenes if s != scene],
            "rigidbody_world": rigidbody_world(scene.rigidbody_world),
            **settings(scene),
        },
        "collections": [
            {
                "name": c.name,
                "children": [x.name for x in c.children],
                "objects": [x.name for x in c.objects],
                "hide_render": c.hide_render,
                "hide_viewport": c.hide_viewport,
                "hide_select": c.hide_select,
            }
            for c in [scene.collection, *bpy.data.collections]
        ],
        "view_layers": [
            {
                "name": v.name,
                "use": v.use,
                "layer_collections": layer_collections(v.layer_collection, {}),
                # The eye in the outliner (`hide_set`): such an object is left out of the view layer's depsgraph.
                "hidden": [o.name for o in scene.objects if o.hide_get(view_layer=v)],
            }
            for v in scene.view_layers
        ],
    }
    doc["objects"] = [obj(o, in_scene) for o in bpy.data.objects]
    doc["armatures"] = [
        {"name": a.name, "pose_position": a.pose_position, "bones": [bone(b) for b in a.bones],
         "collections": bone_collections(a), **custom(a)}
        for a in bpy.data.armatures
    ]
    doc["meshes"] = [
        {"name": m.name, "shape_keys": name(m.shape_keys), "vertices": len(m.vertices),
         "materials": [name(x) for x in m.materials], **custom(m)}
        for m in bpy.data.meshes
    ]
    doc["shape_keys"] = [shape_keys(k) for k in bpy.data.shape_keys]
    doc["curves"] = [
        {
            "name": c.name,
            "type": c.bl_rna.identifier,
            "shape_keys": name(c.shape_keys),
            "materials": [name(x) for x in c.materials],
            "props": generic(c, skip={"splines"}, depth=1),
            "splines": [spline(s) for s in c.splines],
            **custom(c),
        }
        for c in bpy.data.curves
    ]
    doc["cameras"] = [{"name": c.name, "props": generic(c), **custom(c)} for c in bpy.data.cameras]
    doc["lights"] = [{"name": c.name, "props": generic(c, depth=1), **custom(c)} for c in bpy.data.lights]
    doc["worlds"] = [world(w) for w in bpy.data.worlds]
    # materials by name (their settings and graphs are the parts' captures)
    doc["materials"] = [{"name": m.name, "use_nodes": m.use_nodes, **custom(m)} for m in bpy.data.materials]
    t1 = time.perf_counter()
    animated = []  # (owner, the datablock or embedded node tree with animation data)
    for coll in ANIMATED:
        for idb in getattr(bpy.data, coll, None) or ():
            if getattr(idb, "animation_data", None) is not None:
                animated.append(({"collection": coll, "name": idb.name, "embedded": None}, idb))
            nt = getattr(idb, "node_tree", None) if coll in EMBEDDED else None
            if nt is not None and nt.animation_data is not None:
                animated.append(({"collection": coll, "name": idb.name, "embedded": "node_tree"}, nt))
    # An action's curves resolve their paths on its first user (for their value type).
    users = {}

    def use(strips, idb):
        for s in strips:
            if s.action is not None:
                users.setdefault(s.action.name, idb)
            use(s.strips, idb)

    for _, idb in animated:
        ad = idb.animation_data
        if ad.action is not None:
            users.setdefault(ad.action.name, idb)
        for t in ad.nla_tracks:
            use(t.strips, idb)
    doc["actions"] = []
    for a in bpy.data.actions:
        doc["actions"].append(
            {
                "name": a.name,
                "id_root": a.id_root,
                "frame_range": [num(x) for x in a.frame_range],
                "use_frame_range": a.use_frame_range,
                "use_cyclic": a.use_cyclic,
                "fcurves": [keys.fcurve(fc, users.get(a.name)) for fc in a.fcurves],
            }
        )
    doc["anim"] = [anim(owner, idb, keys) for owner, idb in animated]
    doc["fcurves"] = keys.fcurves
    doc["arrays"] = keys.close()
    t2 = time.perf_counter()
    path = os.path.join(out, "scene.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
    t3 = time.perf_counter()
    print(
        f"SCENE DUMPED {out}: {len(doc['objects'])} objects, {len(keys.fcurves)} fcurves, {keys.n} keys "
        f"({keys.m} with handles); structure {t1 - t0:.1f} s, keys {t2 - t1:.1f} s, json {t3 - t2:.1f} s"
    )
    return path


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) != 1:
        sys.exit("usage: bl -b SCENE.blend --python scene_dump.py -- OUTDIR")
    dump(argv[0])
