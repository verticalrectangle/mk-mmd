"""Group 6's extension of Blender's backend (colour and ribbons: build/breathe.py, build/ribbons.py): the Blender-only
tooling and modelling those stages do, moved here as it was (docs/native_build.md, "Layer 3"; the porting guide's
"When a verb is missing"). A stage calls them as `ctx.sc.ext("g6").fn(ctx.sc, ...)`; each docstring is the contract a
native twin (`mkmmd/native/scn_ext_g6.py`) is written from, or says "Blender only"."""
import os
from contextlib import contextmanager

import bpy
import numpy as np

from .scn_bpy import _ID_TYPE

# a mesh attribute's data type -> (the foreach key of its values, components a value)
ATTR_KEY = {"FLOAT": ("value", 1), "INT": ("value", 1), "INT8": ("value", 1), "BOOLEAN": ("value", 1),
            "FLOAT2": ("vector", 2), "INT32_2D": ("value", 2), "FLOAT_VECTOR": ("vector", 3), "FLOAT_COLOR": ("color", 4),
            "BYTE_COLOR": ("color", 4), "QUATERNION": ("value", 4)}
LINKED = ("materials", "node_groups", "lights", "worlds", "meshes")      # what `linked` links, in this order


# ------------------------------------------------------------------------------------------------------ ribbons
def centre_line_object(sc, name, P, F, wscale, s, mats, collection, parent):
    """A ribbon's centre line as a mesh object `name` (mesh datablock of the same name) in `collection`, parented to
    `parent` (identity parent inverse): `P` [n, 3] its vertices, n - 1 edges joining each to the next (no faces), the
    POINT attributes `mk_f` (FLOAT_VECTOR, `F` [n, 3]), `mk_w` (FLOAT, `wscale` [n]), `mk_s` (FLOAT, `s` [n]) stored
    as float32 in that order, `mats` (material handles) its slots in order. A mesh of the name that nothing uses is
    removed first; an object of the name must not exist (the stage refuses one). Returns the object."""
    old = bpy.data.meshes.get(name)
    if old is not None and old.users == 0:
        bpy.data.meshes.remove(old)
    me = bpy.data.meshes.new(name)
    n = len(P)
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    me.edges.add(n - 1)
    me.edges.foreach_set("vertices", np.stack([np.arange(n - 1), np.arange(1, n)], 1).astype(np.int32).ravel())
    for key, vals, kind in (("mk_f", F, "FLOAT_VECTOR"), ("mk_w", wscale, "FLOAT"), ("mk_s", s, "FLOAT")):
        a = me.attributes.new(key, kind, "POINT")
        a.data.foreach_set("vector" if kind == "FLOAT_VECTOR" else "value", np.asarray(vals, np.float32).ravel())
    for m in mats:
        me.materials.append(m)
    me.update()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    ob.parent = parent
    return ob


# ------------------------------------------------------------------------------------------------------ breathe
def probe_argv(sc, start_file, job_path, result_path):
    """The command line (a list of strings) of a build job run in a process of its own: a background Blender
    started from `start_file` running `mkmmd.blender.runtime.main()` on `job_path`, writing `result_path`; exit
    code 3 on a Python error. Blender only (a native build's probe would run the native runner)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    boot = f"import sys; sys.path.insert(0, {root!r}); from mkmmd.blender import runtime; runtime.main()"
    return [bpy.app.binary_path, "-b", start_file, "-y", "--python-exit-code", "3", "--python-expr", boot, "--",
            job_path, result_path]


@contextmanager
def linked(sc, path, choose):
    """Link datablocks of the scene file `path` into this scene for the time of a `with`: `choose(names)` is given
    {kind: [the names the file holds, in its order]} for the kinds LINKED and returns {kind: [names to link, in
    order]} for every one of them; the block gets {kind: [the linked handle, or None where none came, in that
    order]}. On leaving, every library a linked thing came from is removed (with what it brought). Blender only."""
    with bpy.data.libraries.load(path, link=True) as (src, dst):
        want = choose({k: list(getattr(src, k)) for k in LINKED})
        for k in LINKED:
            setattr(dst, k, list(want[k]))
    got = {k: list(getattr(dst, k)) for k in LINKED}
    libs = {x.library for k in LINKED for x in got[k] if x is not None and x.library is not None}
    try:
        yield got
    finally:
        for lib in libs:
            bpy.data.libraries.remove(lib)


_NODE_BASE = None


def node_settings(sc, node):
    """A node's own settings: [(identifier, kind)] in RNA order, without the properties every node has (Node's),
    `rna_type` and collections; kind "ID" (a pointer to a datablock), "STRUCT" (a pointer to other data, as a colour
    ramp) or "VALUE" (a number, vector, enum, string or bool). Blender only (reflection)."""
    global _NODE_BASE
    if _NODE_BASE is None:
        _NODE_BASE = {p.identifier for p in bpy.types.Node.bl_rna.properties} | {"rna_type"}
    out = []
    for p in node.bl_rna.properties:
        if p.identifier in _NODE_BASE or p.type == "COLLECTION":
            continue
        if p.type == "POINTER":
            out.append((p.identifier, "ID" if _is_id(p.fixed_type) else "STRUCT"))
        else:
            out.append((p.identifier, "VALUE"))
    return out


def _is_id(struct):
    """Whether an RNA struct definition is an ID type (its base chain reaches ID)."""
    while struct is not None:
        if struct.identifier == "ID":
            return True
        struct = struct.base
    return False


def animated(sc, owner):
    """The data paths animated on `owner` (any datablock, or None): its action's F-curves, its NLA strips' actions'
    F-curves and its drivers. A set of strings (empty without animation data)."""
    ad = getattr(owner, "animation_data", None) if owner is not None else None
    if ad is None:
        return set()
    paths = set()
    for act in [ad.action] + [s.action for t in ad.nla_tracks for s in t.strips]:
        if act is not None:
            paths.update(fc.data_path for fc in act.fcurves)
    paths.update(d.data_path for d in ad.drivers)
    return paths


def driver(sc, owner, path):
    """The driver F-curve on `owner`'s `path` (the first of its drivers with that data path, any index), or None.
    Its `driver.type` and `driver.expression` are handle reads."""
    ad = owner.animation_data
    return next((d for d in (ad.drivers if ad else ()) if d.data_path == path), None)


def extend_driver(sc, fc, variables, expression):
    """Add single-property variables [(name, target id, data_path)] after the driver's own (of the driver F-curve
    `fc`) and set its expression (its type and other variables kept)."""
    d = fc.driver
    for name, idb, data_path in variables:
        v = d.variables.new()
        v.name, v.type = name, "SINGLE_PROP"
        v.targets[0].id_type, v.targets[0].id, v.targets[0].data_path = (_ID_TYPE.get(type(idb).__name__, "OBJECT"),
                                                                          idb, data_path)
    d.expression = expression


def escape_identifier(sc, name):
    """`name` escaped for a data path's ["..."]: backslash, double quote and the control characters \\a \\b \\f \\n
    \\r \\t \\v written as backslash sequences; everything else as it is."""
    return bpy.utils.escape_identifier(name)


def _pixels(img):
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    return px


def same_image(sc, ia, ib):
    """Whether two images (handles, either may be linked or None) hold the same picture: both None; both packed with
    the same bytes; both unpacked files at the same absolute path (each resolved against its own library); else the
    same size and pixels within half a level (0.5 / 255). Blender only (images)."""
    if ia is None or ib is None:
        return ia is ib
    if ia.packed_file is not None and ib.packed_file is not None:
        return ia.packed_file.size == ib.packed_file.size and ia.packed_file.data == ib.packed_file.data
    if ia.source == "FILE" and ib.source == "FILE" and ia.packed_file is None and ib.packed_file is None:
        return os.path.normpath(bpy.path.abspath(ia.filepath)) == \
            os.path.normpath(bpy.path.abspath(ib.filepath, library=ib.library))
    if tuple(ia.size) != tuple(ib.size):
        return False
    pa, pb = _pixels(ia), _pixels(ib)
    return pa.shape == pb.shape and float(np.abs(pa - pb).max(initial=0.0)) <= 0.5 / 255.0


def copy_image(sc, ib, name):
    """This scene's own copy of the image `ib` (a linked one) named `name`: a local image of that name is taken as it
    is; else an unpacked file image is loaded from its absolute path (a new image, renamed), any other copied by its
    pixels (size, float buffer, alpha) and packed; the colour space and alpha mode are `ib`'s. Blender only."""
    have = bpy.data.images.get(name)
    if have is not None and have.library is None:
        return have
    if ib.source == "FILE" and ib.packed_file is None:
        img = bpy.data.images.load(bpy.path.abspath(ib.filepath, library=ib.library), check_existing=False)
        img.name = name
    else:
        w, h = ib.size
        img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=ib.is_float)
        img.pixels.foreach_set(_pixels(ib))
        img.pack()
    img.colorspace_settings.name = ib.colorspace_settings.name
    img.alpha_mode = ib.alpha_mode
    return img


def attribute(sc, me, name):
    """The mesh datablock `me`'s attribute `name` as (domain, data_type, values [count * components] flat: float32
    for FLOAT* and BYTE_COLOR types, int32 else), or None when it has none of a type in ATTR_KEY."""
    at = me.attributes.get(name)
    if at is None or at.data_type not in ATTR_KEY:
        return None
    key, comp = ATTR_KEY[at.data_type]
    vals = np.empty(len(at.data) * comp, np.float32 if at.data_type.startswith(("FLOAT", "BYTE")) else np.int32)
    at.data.foreach_get(key, vals)
    return at.domain, at.data_type, vals


def set_attribute(sc, me, name, data_type, domain, values):
    """Write `values` (flat, as `attribute` gives them) into the mesh datablock `me`'s attribute `name`, made with
    `data_type` and `domain` when it has none (an existing one keeps its own type)."""
    at = me.attributes.get(name) or me.attributes.new(name, data_type, domain)
    at.data.foreach_set(ATTR_KEY[data_type][0], values)
