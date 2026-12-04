"""Blender's defaults for everything the native scene model makes new (mkmmd/native/model.py), and the cases that pin
its rules (unique names, clamping, 32-bit storage, custom properties).

    bl -b --factory-startup --python mkmmd/blender/rna_dump.py -- mkmmd/native/rna_defaults.json [tests/data/native_model.json]

The first file (`rna_defaults.json`):

- `schemas`: per RNA struct (by its identifier) every property: `type` (BOOLEAN, INT, FLOAT, STRING, ENUM, POINTER,
  COLLECTION), `length` (0 a scalar; a matrix's flattened length, `dims` its shape), `readonly`, `range` (hard min and
  max of an INT or FLOAT), `f64` (a FLOAT that keeps a 64-bit write: most are stored in 32 bits), `items` and `flag` (an
  enum), `fixed_type` (a pointer's or collection's struct), `id` (a pointer to a datablock), and `default`: the value
  as a NEW instance has it (made and read, not `bl_rna`'s default), as the scene file writes it.
- `templates`: per kind made new (`object/EMPTY`, `constraint/object/IK`, `constraint/bone/IK`, `modifier/HOOK`,
  `camera`, `light/SPOT`, `curve`, `spline/NURBS`, `action`, `fcurve`, `driver`, `nla_track`, `strip`, `anim`,
  `marker`, `collection`, `armature`, `bone`, `pose_bone`, `shape_keys`, `key_block`, `keyframe`...): the record the
  scene file (`scene_dump.py`) holds for a new one, and `struct`: its RNA struct.

- `rules`: what a write changes besides the property written, as Blender did it: `curve_dimensions` (a curve's fill
  mode after its `dimensions` change, by the fill mode before; `fill_items`, the fill modes each dimension takes).
- `addons`: the add-ons enabled first, as a build enables them (their registered properties, mmd_tools' `mmd_type`,
  `hide`, `select` on every object, are in a new instance's record as the scene dump writes them).

The second (optional) is the test data of `tests/test_native_model.py`: Blender's answers to the model's rules.
"""

import ast
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_dump as sd  # noqa: E402

CONSTRAINT_SKIP = set()
ADDONS = ["bl_ext.user_default.mmd_tools"]  # as mkmmd.blender.runtime enables it (mk.toml `mmd_addon`'s default)
MODIFIERS = ["ARMATURE", "MESH_CACHE", "HOOK", "SURFACE_DEFORM", "DISPLACE", "TRIANGULATE", "COLLISION", "CLOTH", "NODES"]
LIGHTS = ["POINT", "SUN", "SPOT", "AREA"]
SPLINES = ["POLY", "NURBS", "BEZIER"]
PROBE = 0.1  # a write that tells a 32-bit float from a 64-bit one


def clear():
    for coll in ("objects", "meshes", "curves", "cameras", "lights", "armatures", "actions", "collections",
                 "materials", "node_groups", "images", "worlds", "textures"):
        for x in list(getattr(bpy.data, coll)):
            getattr(bpy.data, coll).remove(x)
    bpy.context.scene.timeline_markers.clear()


def value(p, v):
    if p.type == "POINTER":
        if v is None:
            return None
        return sd.idref(v) if isinstance(v, bpy.types.ID) else None
    if p.type == "COLLECTION":
        return None
    try:
        return sd.simple(p, v)
    except TypeError:
        return None


def is_f64(s, p):
    """Writes PROBE (or a value inside the hard range) and reads it back: True when it kept 64 bits."""
    if p.type != "FLOAT" or p.is_readonly or p.array_length:
        return None
    old = getattr(s, p.identifier)
    x = min(max(PROBE, p.hard_min), p.hard_max)
    if x != PROBE:
        x = p.hard_min + (p.hard_max - p.hard_min) * 0.3 if p.hard_max - p.hard_min < 1e30 else x
    try:
        setattr(s, p.identifier, x)
        back = getattr(s, p.identifier)
        setattr(s, p.identifier, old)
    except Exception:
        return None
    return back == x and float(__import__("numpy").float32(x)) != x


class Schemas:
    def __init__(self):
        self.out = {}

    def add(self, s, depth=3):
        r = s.bl_rna
        name = r.identifier
        if name in self.out or depth < 0:
            return name
        props = {}
        self.out[name] = {"base": r.base.identifier if r.base else None, "props": props}
        for p in r.properties:
            k = p.identifier
            if k == "rna_type":
                continue
            d = {"type": p.type, "readonly": bool(p.is_readonly)}
            if p.type in ("INT", "FLOAT", "BOOLEAN"):
                d["length"] = int(p.array_length)
                dims = [int(x) for x in p.array_dimensions if x]
                if len(dims) > 1:
                    d["dims"] = dims
                d["subtype"] = p.subtype
            if p.type in ("INT", "FLOAT"):
                d["range"] = [int(p.hard_min), int(p.hard_max)] if p.type == "INT" else [sd.num(p.hard_min),
                                                                                         sd.num(p.hard_max)]
            if p.type == "ENUM":
                d["items"] = [e.identifier for e in p.enum_items]
                d["flag"] = bool(p.is_enum_flag)
                live = None if p.is_readonly or p.is_enum_flag else live_items(s, p)
                if live is not None and set(live) - set(d["items"]):  # items made at run time, or by context
                    static = d["items"]
                    if set(static) <= set(live) or len(static) == 1:  # the type's list a placeholder
                        d["items"] = live
                    else:  # this instance's context (a 2D curve's fill modes): every item either takes
                        d["items"] = static + [x for x in live if x not in static]
                    d["dynamic"] = True
            if p.type in ("POINTER", "COLLECTION"):
                d["fixed_type"] = p.fixed_type.identifier
                d["id"] = is_id(p.fixed_type)
            if p.type == "STRING":
                d["length"] = int(p.length_max)
            try:
                v = getattr(s, k)
            except Exception:
                d["unreadable"] = True
                props[k] = d
                continue
            d["default"] = value(p, v)
            f = is_f64(s, p)
            if f:
                d["f64"] = True
            props[k] = d
            if p.type == "POINTER" and v is not None and not isinstance(v, bpy.types.ID):
                self.add(v, depth - 1)
            if p.type == "COLLECTION" and k in sd.COLLECTIONS:
                for x in list(v)[:1]:
                    if not isinstance(x, bpy.types.ID):
                        self.add(x, depth - 1)
        return name


def is_id(struct):
    while struct is not None:
        if struct.identifier == "ID":
            return True
        struct = struct.base
    return False


class NoKeys(sd.Keys):
    """scene_dump's key table without its files (a new curve's record)."""

    def __init__(self):
        self.n = 0
        self.m = 0
        self.fcurves = []

    def write(self, file, a):
        pass


def enable_addons():
    import addon_utils
    for a in ADDONS:
        addon_utils.enable(a, default_set=True)  # fails loudly: a table without them is not the build's
    return ADDONS


def curve_rules():
    """A curve's fill mode after a change of `dimensions`, from each fill mode the old dimension takes."""
    out = {"fill_items": {}, "after": {}}
    for dims in ("2D", "3D"):
        cu = bpy.data.curves.new("rules", "CURVE")
        cu.dimensions = dims
        out["fill_items"][dims] = enums(cu).get("fill_mode") or [e.identifier for e in
                                                                 cu.bl_rna.properties["fill_mode"].enum_items]
        bpy.data.curves.remove(cu)
    for old, new in (("2D", "3D"), ("3D", "2D")):
        out["after"][f"{old}->{new}"] = {}
        for fill in out["fill_items"][old]:
            cu = bpy.data.curves.new("rules", "CURVE")
            cu.dimensions = old
            cu.fill_mode = fill
            cu.dimensions = new
            out["after"][f"{old}->{new}"][fill] = cu.fill_mode
            bpy.data.curves.remove(cu)
    return out


def make(out, cases_path):
    addons = enable_addons()
    clear()
    S = Schemas()
    T = {}
    scene = bpy.context.scene
    coll = scene.collection

    def tpl(key, rec, struct):
        T[key] = {"struct": S.add(struct), "record": rec}
        e = enums(struct)
        if e:
            T[key]["enums"] = e

    def new_object(name, data):
        ob = bpy.data.objects.new(name, data)
        coll.objects.link(ob)
        return ob

    # objects of each kind and their data
    empty = new_object("empty", None)
    mesh = new_object("mesh", bpy.data.meshes.new("mesh"))
    cu = bpy.data.curves.new("curve", "CURVE")
    curve = new_object("curve", cu)
    cam = new_object("camera", bpy.data.cameras.new("camera"))
    lamp = new_object("light", bpy.data.lights.new("light", "POINT"))
    arm_data = bpy.data.armatures.new("armature")
    arm = new_object("armature", arm_data)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones.new("bone")
    eb.tail = (0, 0, 1)
    bpy.ops.object.mode_set(mode="OBJECT")
    names = {o.name for o in scene.objects}
    for ob in (empty, mesh, curve, cam, lamp, arm):
        tpl(f"object/{ob.type}", sd.obj(ob, names), ob)
    tpl("armature", {"name": arm_data.name, "pose_position": arm_data.pose_position, "bones": [],
                     "collections": sd.bone_collections(arm_data), **sd.custom(arm_data)}, arm_data)
    tpl("bone", sd.bone(arm_data.bones[0]), arm_data.bones[0])
    pb = arm.pose.bones[0]
    tpl("pose_bone", sd.pose_bone(pb), pb)
    tpl("pose", {"ik_solver": arm.pose.ik_solver,
                 "ik_param": sd.generic(arm.pose.ik_param) if arm.pose.ik_param is not None else None,
                 "bones": []}, arm.pose)
    tpl("mesh", {"name": mesh.data.name, "shape_keys": None, "vertices": 0, "materials": [], **sd.custom(mesh.data)},
        mesh.data)
    tpl("camera", {"name": cam.data.name, "props": sd.generic(cam.data), **sd.custom(cam.data)}, cam.data)
    for k in LIGHTS:
        ld = bpy.data.lights.new(f"light_{k}", k)
        tpl(f"light/{k}", {"name": ld.name, "props": sd.generic(ld, depth=1), **sd.custom(ld)}, ld)
    tpl("curve", {"name": cu.name, "type": cu.bl_rna.identifier, "shape_keys": None, "materials": [],
                  "props": sd.generic(cu, skip={"splines"}, depth=1), "splines": [], **sd.custom(cu)}, cu)
    for k in SPLINES:
        sp = cu.splines.new(k)
        tpl(f"spline/{k}", sd.spline(sp), sp)
        if k == "BEZIER":
            sp.bezier_points.add(1)
            tpl("bezier_point", sd.spline(sp)["bezier_points"][-1], sp.bezier_points[-1])
        else:
            sp.points.add(1)
            tpl("spline_point", sd.spline(sp)["points"][-1], sp.points[-1])
    # constraints of every type, on an object and on a pose bone
    types = [e.identifier for e in bpy.types.Constraint.bl_rna.properties["type"].enum_items]
    refused = {}
    for k in types:
        for where, owner in (("object", empty), ("bone", pb)):
            try:
                c = owner.constraints.new(k)
            except Exception as e:  # noqa: BLE001: named in the table
                refused[f"constraint/{where}/{k}"] = str(e)
                continue
            tpl(f"constraint/{where}/{k}", sd.constraint(c), c)
            owner.constraints.remove(c)
    for k in MODIFIERS:
        m = mesh.modifiers.new(k.lower(), k)
        tpl(f"modifier/{k}", sd.modifier(m), m)
        mesh.modifiers.remove(m)
    # shape keys
    basis = mesh.shape_key_add(name="Basis")
    block = mesh.shape_key_add(name="Key")
    key = mesh.data.shape_keys
    rec = sd.shape_keys(key)
    tpl("key_block", rec["blocks"][1], block)
    rec["blocks"] = []
    tpl("shape_keys", rec, key)
    tpl("key_block_basis", sd.shape_keys(key)["blocks"][0], basis)
    # animation: actions, F-curves, keys, NLA, drivers
    act = bpy.data.actions.new("action")
    keys = NoKeys()
    tpl("action", {"name": act.name, "id_root": act.id_root, "frame_range": [sd.num(x) for x in act.frame_range],
                   "use_frame_range": act.use_frame_range, "use_cyclic": act.use_cyclic, "fcurves": []}, act)
    fc = act.fcurves.new("location", index=0)
    tpl("fcurve", keys.fcurves[keys.fcurve(fc, empty)], fc)
    fc.keyframe_points.add(1)
    kp = fc.keyframe_points[0]
    tpl("keyframe", {k: sd.plain(getattr(kp, k)) for k in
                     ("co", "handle_left", "handle_right", "handle_left_type", "handle_right_type", "interpolation",
                      "easing", "back", "amplitude", "period", "type")}, kp)
    ad = empty.animation_data_create()
    tpl("anim", sd.anim({"collection": "objects", "name": empty.name, "embedded": None}, empty, NoKeys()), ad)
    ad.action = act
    T["action_assigned"] = {"struct": "Action", "record": {"id_root": act.id_root}}
    tr = ad.nla_tracks.new()
    tpl("nla_track", {"name": tr.name, "mute": tr.mute, "is_solo": tr.is_solo, "strips": []}, tr)
    st = tr.strips.new("strip", 1, act)
    tpl("strip", sd.strip(st, NoKeys()), st)
    dfc = empty.driver_add("location", 1)
    dk = NoKeys()
    drec = sd.driver(dfc, dk, empty)
    drec["fcurve_record"] = dk.fcurves[0]
    tpl("driver", drec, dfc.driver)
    S.add(dfc)
    for k in [e.identifier for e in bpy.types.FModifier.bl_rna.properties["type"].enum_items]:
        if k == "NULL":
            continue
        try:
            fm = fc.modifiers.new(k)
        except Exception as e:  # noqa: BLE001: named in the table
            refused[f"fmodifier/{k}"] = str(e)
            continue
        tpl(f"fmodifier/{k}", sd.generic(fm, depth=3), fm)
        fc.modifiers.remove(fm)
    var = dfc.driver.variables.new()
    tpl("driver_variable", {"name": var.name, "type": var.type,
                            "targets": [sd.target(t, var.type) for t in var.targets]}, var)
    S.add(var.targets[0])
    m = scene.timeline_markers.new("marker", frame=1)
    tpl("marker", {"name": m.name, "frame": m.frame, "camera": sd.name(m.camera)}, m)
    c = bpy.data.collections.new("collection")
    tpl("collection", {"name": c.name, "children": [], "objects": [], "hide_render": c.hide_render,
                       "hide_viewport": c.hide_viewport, "hide_select": c.hide_select}, c)
    S.add(scene, depth=0)
    # the scene's settings (scene_dump.settings) to the depth the dump walks them, and a world
    S.add(scene.render, depth=5)
    S.add(scene.view_settings, depth=3)
    S.add(scene.display_settings)
    S.add(scene.sequencer_colorspace_settings)
    S.add(scene.eevee, depth=2)
    S.add(scene.display, depth=2)
    S.add(scene.unit_settings)
    sl = bpy.context.preferences.studio_lights.get(scene.display.shading.studio_light)
    if sl is not None:
        S.add(sl, depth=1)
    w = bpy.data.worlds.new("world")
    tpl("world", sd.world(w), w)
    mat = bpy.data.materials.new("material")
    tpl("material", {"name": mat.name, "use_nodes": mat.use_nodes, **sd.custom(mat)}, mat)
    # ID's own properties (what the bake leaves out of a datablock's record)
    S.out["ID"] = {"base": None, "props": {p.identifier: {"type": p.type, "readonly": bool(p.is_readonly)}
                                           for p in bpy.types.ID.bl_rna.properties if p.identifier != "rna_type"}}
    # colour management's run-time items: every display's transforms, every transform's looks (rules["colour"])
    colour = colour_rules(scene)
    vsp = S.out["ColorManagedViewSettings"]["props"]
    vsp["view_transform"]["items"] = sorted({x for v in colour["view_transforms"].values() for x in v})
    vsp["look"]["items"] = sorted({x for v in colour["looks"].values() for x in v})
    vsp["view_transform"]["dynamic"] = vsp["look"]["dynamic"] = True
    # every enum whose items Blender makes at run time, by `Struct.prop`: its items; the view transforms of the
    # scene's display device, and the looks per view transform
    dynamic = {f"{s}.{k}": p["items"] for s, d in S.out.items() for k, p in d["props"].items() if p.get("dynamic")}
    dynamic["ColorManagedViewSettings.view_transform"] = colour["view_transforms"][scene.display_settings.display_device]
    dynamic["ColorManagedViewSettings.look"] = colour["looks"]
    dynamic["ColorManagedViewSettings.look"] = colour["looks"]
    # the units each unit system offers
    us = scene.unit_settings
    old_system = us.system
    up = us.bl_rna.properties
    units = [k for k in ("length_unit", "mass_unit", "time_unit", "temperature_unit") if k in up]
    by_system = {}
    for system in [e.identifier for e in up["system"].enum_items]:
        us.system = system
        by_system[system] = {k: live_items(us, up[k]) or [e.identifier for e in up[k].enum_items] for k in units}
    us.system = old_system
    usp = S.out["UnitSettings"]["props"]
    for k in units:
        dynamic[f"UnitSettings.{k}"] = {system: v[k] for system, v in by_system.items()}
        usp[k]["items"] = sorted({x for v in by_system.values() for x in v[k]})
        usp[k]["dynamic"] = True
    doc = {"blender": bpy.app.version_string, "addons": addons, "refused": refused, "templates": T, "schemas": S.out,
           "dynamic_enums": dynamic, "rules": {"curve_dimensions": curve_rules(), "colour": colour}}
    with open(out, "w") as f:
        json.dump(doc, f, indent=None, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)
    print(f"RNA DEFAULTS {out}: {len(T)} templates, {len(S.out)} structs, refused {sorted(refused)}")
    if cases_path:
        cases(cases_path)


def live_items(s, p):
    """The items enum `p` of this instance takes, read off Blender's refusal of an item it does not take (None when
    its setter refuses otherwise)."""
    try:
        setattr(s, p.identifier, "\x01")
    except TypeError as e:
        m = str(e)
        i = m.find(" not found in (")
        if i < 0:
            return None
        items = ast.literal_eval(m[i + len(" not found in "):].strip())
        return [items] if isinstance(items, str) else list(items)
    except Exception:  # noqa: BLE001: a setter that refuses otherwise: the static items stand
        return None
    return None


def enums(s):
    """The items an enum of this instance takes, where they differ from its type's (a constraint's spaces on an
    object)."""
    out = {}
    for p in s.bl_rna.properties:
        if p.type != "ENUM" or p.is_readonly or p.is_enum_flag:
            continue
        items = live_items(s, p)
        if items is not None and items != [x.identifier for x in p.enum_items]:
            out[p.identifier] = items
    return out


def colour_rules(scene):
    """Colour management's run-time items: the view transforms each display device offers and the looks each view
    transform offers (the schema's items of `view_transform` and `look` are their unions), and what a look becomes
    when the transform changes (`look_after_transform`)."""
    ds, vs = scene.display_settings, scene.view_settings
    old = (ds.display_device, vs.view_transform, vs.look)
    out = {"view_transforms": {}, "looks": {}}
    P = vs.bl_rna.properties
    for dev in live_items(ds, ds.bl_rna.properties["display_device"]) or [old[0]]:
        ds.display_device = dev
        out["view_transforms"][dev] = live_items(vs, P["view_transform"])
        for vt in out["view_transforms"][dev]:
            if vt not in out["looks"]:
                vs.view_transform = vt
                out["looks"][vt] = live_items(vs, P["look"])
    # on the scene's display: a look, then another view transform: what the look becomes
    ds.display_device = old[0]
    vts = out["view_transforms"][old[0]]
    a = next((vt for vt in vts if any(lk != "None" for lk in out["looks"][vt])), None)
    if a is not None:
        vs.view_transform = a
        lk = next(x for x in out["looks"][a] if x != "None")
        vs.look = lk
        b = next((vt for vt in vts if vt != a and lk not in out["looks"][vt]), next(vt for vt in vts if vt != a))
        vs.view_transform = b
        out["look_after_transform"] = {"transform": a, "look": lk, "then_transform": b, "look_after": vs.look}
    ds.display_device, vs.view_transform, vs.look = old
    return out


def attempt(f):
    try:
        return {"value": sd.plain(f())}
    except Exception as e:  # noqa: BLE001: the error is the case
        return {"error": type(e).__name__, "message": str(e)}


def cases(path):
    """Blender's answers to the model's rules."""
    clear()
    C = {}
    D = bpy.data
    scene = bpy.context.scene
    # unique names of datablocks
    n = [D.objects.new("a", None).name for _ in range(3)]
    D.objects.remove(D.objects["a.001"])
    n.append(D.objects.new("a", None).name)        # the lowest free number
    n.append(D.objects.new("a.001", None).name)    # a numbered name taken: the next free
    n.append(D.objects.new("a.5", None).name)
    n.append(D.objects.new("a.5", None).name)
    n.append(D.objects.new("a.", None).name)
    n.append(D.objects.new("a.0001", None).name)
    n.append(D.objects.new("a.0001", None).name)
    C["objects_new"] = {"order": ["a", "a", "a", "-a.001", "a", "a.001", "a.5", "a.5", "a.", "a.0001", "a.0001"],
                        "names": n}
    for i in range(1000):
        D.objects.new("b", None)
    over = [D.objects.new("b", None).name, D.objects.new("b.999", None).name]
    D.objects.remove(D.objects["b.500"])
    over.append(D.objects.new("b.999", None).name)
    C["past_999"] = {"made": "1000 x 'b', then 'b', 'b.999', remove 'b.500', 'b.999'", "names": over}
    long = "x" * 70
    multi = "é" * 40
    C["long_names"] = {"ascii70": D.objects.new(long, None).name, "ascii70_again": D.objects.new(long, None).name,
                       "e_acute40": D.objects.new(multi, None).name, "e_acute40_again": D.objects.new(multi, None).name}
    C["per_kind"] = {"mesh_a": D.meshes.new("a").name, "camera_a": D.cameras.new("a").name,
                     "action_a": D.actions.new("a").name}
    ob = D.objects["a"]
    r = []
    ob.name = "a.002"
    r.append(ob.name)
    ob.name = "fresh"
    r.append(ob.name)
    C["rename"] = {"order": ["a -> a.002 (taken)", "-> fresh"], "names": r}
    for x in ("b", "a", "C", "a10", "a2", "A", "_z", "Z1", "z0"):
        D.lights.new(x, "POINT")
    C["iteration_order"] = [x.name for x in D.lights]
    # names within a stack or list
    clear()
    e = D.objects.new("e", None)
    scene.collection.objects.link(e)
    cn = [e.constraints.new("IK").name, e.constraints.new("IK").name, e.constraints.new("COPY_LOCATION").name]
    e.constraints[2].name = "IK"
    cn.append(e.constraints[2].name)
    C["constraint_names"] = cn
    C["constraint_order_after_remove"] = attempt(lambda: (e.constraints.remove(e.constraints[0]),
                                                          [c.name for c in e.constraints])[1])
    me = D.objects.new("m", D.meshes.new("m"))
    C["modifier_names"] = [me.modifiers.new("Hook", "HOOK").name, me.modifiers.new("Hook", "HOOK").name]
    ad = e.animation_data_create()
    C["nla_track_names"] = [ad.nla_tracks.new().name, ad.nla_tracks.new().name]
    act = D.actions.new("act")
    C["strip_names"] = [ad.nla_tracks[0].strips.new("s", 1, act).name, ad.nla_tracks[1].strips.new("s", 100, act).name]
    C["marker_names"] = [scene.timeline_markers.new("m", frame=1).name, scene.timeline_markers.new("m", frame=2).name]
    C["key_block_names"] = [me.shape_key_add(name="K").name, me.shape_key_add(name="K").name,
                            me.shape_key_add().name, me.shape_key_add().name]
    C["vertex_group_names"] = [me.vertex_groups.new(name="g").name, me.vertex_groups.new(name="g").name]
    # writes: clamping, 32-bit storage, enums, unknown names
    c = e.constraints.new("COPY_ROTATION")
    w = {}
    for prop, val in (("influence", 2.0), ("influence", -1.0), ("influence", 0.3), ("influence", float("nan"))):
        w[f"constraint.{prop}={val}"] = attempt(lambda: (setattr(c, prop, val), getattr(c, prop))[1])
    k = e.constraints.new("IK")
    for prop, val in (("chain_count", 1000), ("chain_count", -3), ("iterations", 0), ("pole_angle", 10.0),
                      ("chain_count", 2.5), ("chain_count", True)):
        w[f"ik.{prop}={val}"] = attempt(lambda: (setattr(k, prop, val), getattr(k, prop))[1])
    w["ik.owner_space=BOGUS"] = attempt(lambda: setattr(k, "owner_space", "BOGUS"))
    w["ik.no_such=1"] = attempt(lambda: setattr(k, "no_such", 1))
    w["ik.target=mesh_data"] = attempt(lambda: setattr(k, "target", D.meshes["m"]))
    cam = D.cameras.new("cam")
    w["camera.lens=0.1"] = attempt(lambda: (setattr(cam, "lens", 0.1), cam.lens)[1])
    w["object.location=(0.1,1e20,-0.3)"] = attempt(lambda: (setattr(e, "location", (0.1, 1e20, -0.3)), e.location)[1])
    w["object.location=(1,2)"] = attempt(lambda: setattr(e, "location", (1, 2)))
    w["object.rotation_mode=BOGUS"] = attempt(lambda: setattr(e, "rotation_mode", "BOGUS"))
    w["object.hide_render=2"] = attempt(lambda: (setattr(e, "hide_render", 2), e.hide_render)[1])
    w["object.empty_display_size=-1"] = attempt(lambda: (setattr(e, "empty_display_size", -1.0),
                                                         e.empty_display_size)[1])
    w["object.name=''"] = attempt(lambda: (setattr(e, "name", ""), e.name)[1])
    C["writes"] = w
    # custom properties
    cp = {}
    for kk, vv in (("f", 0.3), ("i", 7), ("b", True), ("s", "text"), ("fa", [0.1, 0.2]), ("ia", [1, 2, 3])):
        e[kk] = vv
        cp[kk] = {"value": sd.plain(e[kk]), "ui": attempt(lambda: e.id_properties_ui(kk).as_dict())}
    e.id_properties_ui("f").update(min=0.0, max=1.0)
    e["f"] = 5.0
    cp["f_after_max1_write5"] = sd.plain(e["f"])
    cp["f_ui_after_update"] = sd.plain(e.id_properties_ui("f").as_dict())
    C["custom"] = cp
    # shape key values against their slider range
    sk = me.data.shape_keys.key_blocks["K.001"]
    s_ = {}
    for prop, val in (("value", 5.0), ("value", -3.0), ("slider_max", 0.5), ("value", 0.8), ("slider_min", 0.7),
                      ("slider_min", -20.0), ("slider_max", 20.0), ("slider_max", -11.0)):
        s_[f"{prop}={val}"] = attempt(lambda: (setattr(sk, prop, val), [sk.value, sk.slider_min, sk.slider_max])[1])
    C["shape_key_ranges"] = {"order": "each write then [value, slider_min, slider_max]", "writes": s_}
    C["key_block_frames"] = [b.frame for b in me.data.shape_keys.key_blocks]
    # an action's frame range from its keys
    a2 = D.actions.new("range")
    r = {"empty": list(a2.frame_range)}
    f2 = a2.fcurves.new("location", index=0)
    f2.keyframe_points.add(1)
    f2.keyframe_points[0].co = (5.0, 1.0)
    r["one key at 5"] = list(a2.frame_range)
    f2.keyframe_points.add(1)
    f2.keyframe_points[1].co = (12.0, 2.0)
    f2.keyframe_points[1].handle_right = (20.0, 2.0)
    r["keys 5, 12 (a handle at 20)"] = list(a2.frame_range)
    f3 = a2.fcurves.new("location", index=1)
    f3.keyframe_points.add(1)
    f3.keyframe_points[0].co = (-2.5, 0.0)
    r["and a key at -2.5 on another curve"] = list(a2.frame_range)
    a2.use_frame_range = True
    a2.frame_start, a2.frame_end = 3.0, 4.0
    r["manual 3, 4"] = list(a2.frame_range)
    C["action_frame_range"] = r
    C["fcurves_new_twice"] = attempt(lambda: a2.fcurves.new("location", index=0))
    # a driver's first expression
    e.location[1] = 0.25
    d = e.driver_add("location", 1).driver
    C["driver_add_expression"] = {"location[1]=0.25": d.expression}
    e["cp"] = 7
    C["driver_add_expression"]["custom 7"] = e.driver_add('["cp"]').driver.expression
    C["driver_add_all"] = [f"{x.data_path}[{x.array_index}]" for x in e.driver_add("scale")]
    dv = d.variables.new()
    dv2 = d.variables.new()
    C["driver_variables"] = {"names": [dv.name, dv2.name], "targets": len(dv.targets)}
    dv.type = "LOC_DIFF"
    C["driver_variables"]["LOC_DIFF targets"] = len(dv.targets)
    dv.type = "SINGLE_PROP"
    C["driver_variables"]["back to SINGLE_PROP targets"] = len(dv.targets)
    C["driver_target_id_mesh"] = attempt(lambda: setattr(dv.targets[0], "id", D.meshes["m"]))
    C["driver_target_id_type_default"] = dv.targets[0].id_type
    ka = D.actions.new("key_rooted")
    ka.id_root = "KEY"
    C["action_wrong_root"] = attempt(lambda: (setattr(e.animation_data, "action", ka),
                                              sd.name(e.animation_data.action))[1])
    e["swap"] = 1.5
    e.id_properties_ui("swap").update(min=0.0, max=2.0)
    e["swap"] = 3
    C["custom_type_change"] = {"value": sd.plain(e["swap"]), "ui": sd.plain(e.id_properties_ui("swap").as_dict())}
    # removing a parent and a constraint's target
    p = D.objects.new("p", None)
    ch = D.objects.new("ch", None)
    ch.parent = p
    ch.matrix_parent_inverse[0][3] = 2.0
    cc = ch.constraints.new("COPY_LOCATION")
    cc.target = p
    D.objects.remove(p)
    C["remove_parent"] = {"parent": sd.name(ch.parent), "matrix_parent_inverse_03": ch.matrix_parent_inverse[0][3],
                          "target": sd.name(cc.target)}
    # a strip's name and frames
    act2 = D.actions.new("strip_action")
    g = act2.fcurves.new("location", index=0)
    g.keyframe_points.add(2)
    g.keyframe_points[0].co = (10.0, 0.0)
    g.keyframe_points[1].co = (30.0, 1.0)
    tr = ad.nla_tracks.new()
    st = tr.strips.new("given", 5, act2)
    C["strip_new"] = {"name": st.name, "frame_start": st.frame_start, "frame_end": st.frame_end,
                      "action_frame_start": st.action_frame_start, "action_frame_end": st.action_frame_end}
    C["strip_overlap"] = attempt(lambda: tr.strips.new("again", 20, act2).name)
    # matrix_basis written: the channels Blender decomposes it into (deltas, every rotation mode, negative scale)
    import math
    import random
    from mathutils import Euler, Matrix, Quaternion
    rnd = random.Random(7)
    mb = []
    for mode in ("QUATERNION", "AXIS_ANGLE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        for k in range(4):
            ob = D.objects.new(f"mb_{mode}_{k}", None)
            ob.rotation_mode = mode
            if k >= 2:  # deltas
                ob.delta_location = [rnd.uniform(-2, 2) for _ in range(3)]
                ob.delta_scale = [rnd.uniform(0.5, 2) for _ in range(3)]
                ob.delta_rotation_euler = [rnd.uniform(-3, 3) for _ in range(3)]
                ob.delta_rotation_quaternion = Quaternion([rnd.uniform(-1, 1) for _ in range(4)]).normalized()
            if k == 1:  # a previous rotation (whether the decomposition follows it)
                ob.rotation_euler = (4.0, -5.0, 7.0)
                ob.rotation_quaternion = (-0.5, 0.5, -0.5, 0.5)
            q = Quaternion([rnd.uniform(-1, 1) for _ in range(4)]).normalized()
            if k == 3:
                q = Quaternion((0, 0, 0, 1))  # a half turn
            sc_ = [rnd.uniform(0.3, 3) for _ in range(3)]
            if k == 2:
                sc_[1] = -sc_[1]  # a negative determinant
            M = Matrix.LocRotScale([rnd.uniform(-50, 50) for _ in range(3)], q, sc_)
            before = {c: list(getattr(ob, c)) for c in ("location", "rotation_euler", "rotation_quaternion",
                                                       "rotation_axis_angle", "scale")}
            ob.matrix_basis = M
            mb.append({
                "mode": mode,
                "delta_location": list(ob.delta_location), "delta_scale": list(ob.delta_scale),
                "delta_rotation_euler": list(ob.delta_rotation_euler),
                "delta_rotation_quaternion": list(ob.delta_rotation_quaternion),
                "before": before, "matrix": [x for row in M for x in row],
                "after": {c: list(getattr(ob, c)) for c in ("location", "rotation_euler", "rotation_quaternion",
                                                            "rotation_axis_angle", "scale")},
            })
    C["matrix_basis_set"] = mb
    # the rounding of a float write
    import numpy as np
    C["f32"] = {"influence=0.3": float(c.influence), "float32(0.3)": float(np.float32(0.3))}
    with open(path, "w") as f:
        json.dump(C, f, indent=1, ensure_ascii=False)
    print(f"CASES {path}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) not in (1, 2):
        sys.exit("usage: bl -b --factory-startup --python rna_dump.py -- RNA_DEFAULTS.json [CASES.json]")
    make(argv[0], argv[1] if len(argv) == 2 else None)
