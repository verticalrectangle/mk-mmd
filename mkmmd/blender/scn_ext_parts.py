"""Group 10's extension of Blender's backend (`sc.ext("parts")`, mkmmd.scn): the MAKERS of the parts the scene, sets,
props and cast stages place. Blender only: modelling, becomes a part. Each runs inside `sc.part(...)` (the stage names
it as "mkmmd.blender.scn_ext_parts:<function>", without importing it) when its part is made; the native backend loads
the part instead and never calls them (mkmmd/native/parts.py, ~/mk-scratch/native/specs/parts.md).

  make_set     a [[set]]: its root (placed), its own collection under `Sets`, the library's set builder
  make_prop    a [[prop]] or a [[scatter]] item: its root (unplaced), then a library builder, a PMX model (`pmx_prop`),
               a card file's builder or its `source` .blend (`append_blend`)
  make_member  a [[cast]] model: imported with mmd_tools (cast.import_model, kept in <cache>/cast), named, linked into
               `Cast`, placed, textures relinked, painted, its morph sliders bound (`bind_morphs`)

The code is the stages' as it was, moved (build/cast.py, build/pmxprop.py, build/props.py at baf7a77)."""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from ..core import propcard as PC
from .build import BuildError, link
from .build import cast as CAST
from .build import pmxprop as PMXREF
from .build import props as PROPS
from .library import props as LPROPS
from .library import sets as LSETS
from .library.mesh import box as make_box

PHYSICS_TYPES = ("RIGID_BODY", "JOINT", "RIGID_GRP_OBJ", "JOINT_GRP_OBJ", "TEMPORARY", "TEMPORARY_GRP_OBJ")


def make_set(sc, ctx, coll, spec):
    """Blender only: modelling, becomes a part. The set `spec` ([[set]]: name, kind, at, yaw and the builder's keys):
    its root empty in `coll` placed at `at`, turned by `yaw`, a collection of its name under `coll`, then the library's
    set builder `kind` (mkmmd.blender.library.sets) coloured by the project's palette. Returns (root, collection,
    card)."""
    builders = LSETS.load_all()
    name, kind = spec["name"], spec["kind"]
    if kind not in builders:
        raise BuildError(f"set {name!r}: no set builder {kind!r} (have {sorted(builders)})")
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = 1.0
    coll.objects.link(root)
    root.location = Vector(spec.get("at", (0.0, 0.0, 0.0)))
    root.rotation_euler = Euler((0.0, 0.0, math.radians(float(spec.get("yaw", 0.0)))))
    sub = bpy.data.collections.new(name)
    coll.children.link(sub)
    return root, sub, builders[kind](name, sub, root, spec, ctx.palette)


def make_member(sc, ctx, spec, pmx, physics, coll):
    """Blender only: modelling, becomes a part. The cast member `spec` ([[cast]]) from the model `pmx`: imported
    (cast.import_model, `physics` "mk", "bullet" or "none"), its root, armature and meshes named (mkmmd.core.cast),
    new object linked into `coll`, the root parented to `parent` and placed at `at`, turned by `yaw`, missing
    textures relinked, its materials painted (`materials`), its morph sliders bound. Returns (root, armature,
    meshes, {relinked texture names, missing ones, bound morphs, the painted materials})."""
    from ..core import cast as CN
    root, arm, meshes, new = CAST.import_model(pmx, physics, ctx.cache)
    title = CN.root_name(spec)
    root.name = title
    arm.name = CN.armature_name(spec)
    for i, m in enumerate(meshes):
        m.name = f"{title}_mesh{i}"
    for o in new:
        link(o, coll)
    name = spec["name"]
    if spec.get("parent"):
        par = bpy.data.objects.get(spec["parent"])
        if par is None:
            raise BuildError(f"cast {name!r}: parent object {spec['parent']!r} not found")
        root.parent = par
    root.location = Vector(spec.get("at", (0.0, 0.0, 0.0)))
    root.rotation_euler = Euler((0.0, 0.0, math.radians(float(spec.get("yaw", 0.0)))))
    fixed, missing = relink_textures(meshes, os.path.dirname(pmx))
    painted = CAST.paint(name, meshes, spec.get("materials"), ctx.palette)
    bound = bind_morphs(root, coll)
    return root, arm, meshes, {"textures_relinked": fixed, "textures_missing": missing, "bound_morphs": bound,
                               "materials": painted}


def bind_morphs(root, coll):
    """Bind the model's morph sliders when it has morphs that are not plain shape keys (group, bone, material, UV):
    mmd_tools makes every morph a shape key of a `.placeholder` under the root, whose drivers sum each morph into the
    meshes' shape keys, the bone morphs' constraints and the material morphs' nodes. Returns how many such morphs the
    model has (0: left unbound, its shape keys keyed on the meshes)."""
    mr = root.mmd_root
    n = sum(len(getattr(mr, c)) for c in ("group_morphs", "bone_morphs", "material_morphs", "uv_morphs"))
    if not n:
        return 0
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.mmd_tools.morph_slider_setup(type="BIND")
    for o in root.children_recursive:
        if getattr(o, "mmd_type", "") == "PLACEHOLDER":
            link(o, coll)
            o.hide_render = True
    return n


def relink_textures(meshes, folder):
    """Images whose files are missing: find a file with the same name (any case) under the model's folder and point
    the image at it (packs often move textures into subfolders the PMX does not mention). Returns (relinked, still
    missing) names."""
    index = {}
    for d, _dirs, files in os.walk(folder):
        for f in files:
            index.setdefault(f.lower(), os.path.join(d, f))
    fixed, missing = [], []
    seen = set()
    for m in meshes:
        for slot in m.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                if img is None or img.name in seen or img.source != "FILE":
                    continue
                seen.add(img.name)
                path = bpy.path.abspath(img.filepath)
                if os.path.exists(path):
                    continue
                hit = index.get(os.path.basename(path.replace("\\", "/")).lower())
                if hit:
                    img.filepath = hit
                    img.reload()
                    fixed.append(img.name)
                else:
                    missing.append(img.name)
    return fixed, missing


def mesh_arrays(o):
    """World-space vertices (n, 3) and triangles (m, 3) of a mesh object (rest pose, shape keys at their values)."""
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world, float)
    verts = co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    idx = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", idx)
    return verts, idx.reshape(-1, 3)


def bone_vertex_counts(meshes):
    """{vertex group name: vertices it moves most} over the meshes (mmd_tools' own groups `mmd_*` left out)."""
    counts = {}
    for o in meshes:
        names = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            best, w = None, 1e-4
            for g in v.groups:
                if g.weight > w and not names.get(g.group, "mmd_").startswith("mmd_"):
                    best, w = names[g.group], g.weight
            if best is not None:
                counts[best] = counts.get(best, 0) + 1
    return counts


def rigid_bodies(objs, shift):
    """PMX rigid bodies in the prop frame (after `shift`): {shape, mode, center, rot, half} from the body objects."""
    out = []
    for o in objs:
        if getattr(o, "mmd_type", "") != "RIGID_BODY":
            continue
        M = o.matrix_world
        _t, q, s = M.decompose()
        bb = np.array([list(v) for v in o.bound_box]) * np.array(s)
        lo, hi = bb.min(0), bb.max(0)
        centre = np.array(M @ Vector(((lo + hi) / 2.0 / np.array(s)).tolist())) + shift
        out.append({"shape": o.mmd_rigid.shape, "mode": int(o.mmd_rigid.type), "center": centre.tolist(),
                    "rot": np.array(q.to_matrix()), "half": ((hi - lo) / 2.0).tolist()})
    return out


def collider_specs(name, coll, root, shapes):
    """Hidden objects and card specs for collider shapes (frame = the prop's root)."""
    specs = []
    for i, s in enumerate(shapes):
        if s["kind"] == "box":
            o = make_box(f"{name}_col{i}", s["center"], [2 * h for h in s["half"]], coll, root, collider=True)
            o.rotation_euler = Matrix(np.array(s["rot"]).tolist()).to_euler()
            specs.append({"type": "box", "object": o.name, "rnd": 0.0, "tag": name})
        elif s["kind"] == "sphere":
            specs.append({"type": "sphere", "object": root.name, "c": [round(v, 5) for v in s["c"]],
                          "R": round(s["R"], 5), "tag": name})
        else:
            specs.append({"type": "capsule", "object": root.name, "a": [round(v, 5) for v in s["a"]],
                          "b": [round(v, 5) for v in s["b"]], "R": round(s["R"], 5), "tag": name})
    return specs


def pmx_prop(sc, ctx, name, coll, root, path, spec):
    """Blender only: modelling, becomes a part. Import the PMX `path` as the prop `name` under `root` (mmd_tools, scale
    0.08, rigid bodies included), measure it, strip what a prop does not need (mkmmd.blender.build.pmxprop's docstring);
    returns the automatic card (without the project's extras)."""
    before_collections = {c.name for c in bpy.data.collections}
    had_world = bpy.context.scene.rigidbody_world is not None
    scale = float(spec.get("scale", 1.0))
    origin = spec.get("origin", "floor_center")
    if origin not in PC.ORIGINS:
        raise BuildError(f"prop {name!r}: origin must be one of {PC.ORIGINS}, got {origin!r}")
    try:
        mmd_root, arm, meshes, new = CAST.import_model(path, "bullet")
    except (StopIteration, RuntimeError) as e:
        raise BuildError(f"prop {name!r}: mmd_tools could not import {path}: {e}")
    if not meshes:
        raise BuildError(f"prop {name!r}: {path} has no meshes")
    if scale != 1.0:
        mmd_root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()

    # ---- measure (world space = the model as imported, before the prop's own transform is set)
    tris = []
    for o in meshes:
        verts, idx = mesh_arrays(o)
        if len(idx):
            tris.append(verts[idx])
    if not tris:
        raise BuildError(f"prop {name!r}: {path} has no triangles")
    tris = np.concatenate(tris)
    lo, hi = PC.bounds(tris)
    shift = PC.origin_shift(lo, hi, origin)
    tris = tris + shift
    bodies = rigid_bodies(new, shift)
    counts = bone_vertex_counts(meshes)
    parents = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    part_bones = PC.moving_parts(parents, counts)
    T = Matrix.Translation(Vector(shift.tolist()))
    parts = []
    for b in part_bones:
        bone = arm.data.bones[b]
        head = np.array(arm.matrix_world @ bone.head_local) + shift
        tail = np.array(arm.matrix_world @ bone.tail_local) + shift
        parts.append({"bone": b, "parent": parents[b], "head": [round(float(v), 4) for v in head],
                      "tail": [round(float(v), 4) for v in tail], "vertices": counts[b]})

    # ---- remove what a prop does not need, move the rest under the root
    for o in new:
        if getattr(o, "mmd_type", "") in PHYSICS_TYPES:
            bpy.data.objects.remove(o, do_unlink=True)
    if not had_world and bpy.context.scene.rigidbody_world is not None:
        bpy.ops.rigidbody.world_remove()
    for c in list(bpy.data.collections):
        if c.name not in before_collections and c.name.startswith("RigidBody") and not c.objects:
            bpy.data.collections.remove(c)
    top_objects = [arm] if parts else list(meshes)
    for o in top_objects:
        mw = T @ o.matrix_world
        o.parent = root
        o.matrix_parent_inverse.identity()
        o.matrix_world = mw
    if parts:
        arm.name = f"{name}_arm"
        keep = [arm, *meshes]
    else:
        for o in meshes:
            for md in [m for m in o.modifiers if m.type == "ARMATURE"]:
                o.modifiers.remove(md)
        bpy.data.objects.remove(arm, do_unlink=True)
        keep = list(meshes)
    for i, o in enumerate(meshes):
        o.name = f"{name}_mesh{i}"
    bpy.data.objects.remove(mmd_root, do_unlink=True)
    for o in keep:
        link(o, coll)
    for o in meshes:
        o.hide_render = False
    bpy.context.view_layer.update()

    # ---- textures, card, colliders
    fixed, missing = relink_textures(meshes, os.path.dirname(path))
    card, shapes = PC.make_card(name, path, tris, bodies, parts, arm.name if parts else None, origin=origin)
    card["colliders"] = collider_specs(name, coll, root, shapes)
    card["materials"] = sorted({s.material.name for o in meshes for s in o.material_slots if s.material})
    if missing:
        card["stats"]["textures_missing"] = missing
    if fixed:
        card["stats"]["textures_relinked"] = fixed
    card["stats"]["scale"] = scale
    ctx.log("pmx prop", name, f"{len(tris)} triangles, {len(shapes)} colliders ({card['stats']['colliders_from']}), "
            f"{len(parts)} moving parts, top face: {'rest plane' if 'rest' in card['use'] else 'none'}")
    return card


def append_blend(sc, path, coll, root):
    """Blender only: modelling, becomes a part. A card's `source` .blend: its objects appended into `coll`, the
    unparented ones parented to `root`."""
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = list(src.objects)
    for o in dst.objects:
        if o is None:
            continue
        coll.objects.link(o)
        if o.parent is None:
            o.parent = root


def make_prop(sc, ctx, coll, spec, name, ref, extra_slots=None):
    """Blender only: modelling, becomes a part. Make the prop `name` from card reference `ref` (a library builder, a PMX
    model, a card file with a builder or a `source` .blend): (root, card). Nothing is placed yet; the props stage's
    maker (mkmmd.blender.build.props._part)."""
    LPROPS.load_all()
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = 0.2
    coll.objects.link(root)
    kind, value = PROPS.resolve(ctx, name, ref)
    slots = {**ctx.palette, **(spec.get("slots") or {}), **(extra_slots or {})}      # builders colour by palette slot
    extras = set(spec) & PMXREF.KEYS
    if kind != "pmx":
        extras -= {"scale"}                                      # a library or card prop's own: the root's (_prop)
    if kind != "pmx" and extras:
        raise BuildError(f"prop {name!r}: {sorted(extras)} only apply to pmx props")
    if kind == "library":
        if value not in LPROPS.BUILDERS:
            raise BuildError(f"prop {name!r}: no library prop {value!r} (have {sorted(LPROPS.BUILDERS)})")
        card = LPROPS.BUILDERS[value](name, coll, root, slots)
    elif kind == "pmx":
        if spec.get("slots"):
            ctx.log("WARNING", f"prop {name!r}: slots are ignored, a pmx prop keeps its own materials")
        card = pmx_prop(sc, ctx, name, coll, root, value, spec)
    else:
        with open(value, encoding="utf-8") as fh:
            card = json.load(fh)
        if card.get("builder", "").startswith("library:"):
            card = dict(card, **LPROPS.BUILDERS[card["builder"].split(":", 1)[1]](name, coll, root, slots))
        elif card.get("source"):
            append_blend(sc, ctx.path(card["source"]), coll, root)
        else:
            raise BuildError(f"prop {name!r}: card {ref} has neither a library builder nor a source")
    card = PC.merge_extra(card, spec.get("card_extra"))
    return root, card
