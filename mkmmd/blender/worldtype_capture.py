"""The capture of a kinetic word placed in the world (not screen type) for mkmmd.native.worldtype: run by the part
maker (mkmmd/blender/part_dump.py `_captures`), in Blender, once per word, never in a build.

    capture(folder, object, tree, defaults, neutral, constants)    # make_text's `mk_kinetic` description as args

writes `folder/world.npz` and answers {"letters", "vertices"}. The word is evaluated with every Value node at its
`neutral` value (on a tagged copy of its tree, mkmmd/blender/screentype_capture.py `_tag`) and drawn as the bake draws a
by-frame mesh on a frame (build/bake_lit.py `_Flex.add`: `_geom` in the object's own space, its corners split by the
normals' domain, the base mesh's texture space for Generated):
  P, N (v, 3) f32                        drawn positions and normals, object space, glTF axes
  tris (t, 3) u32, slots (s, 3) i64      triangles grouped by material slot, [[slot, first, count]]
  src (v,) i64                           each drawn vertex's Blender vertex
  named:<source> (v, comp) f32           the attributes the materials read (bake_lit `_corner_data`)
  alias_keys, alias_srcs (a,) str        each read key and the source it names
  generated (), texspace (2, 3) f64      whether the materials read Generated; the base mesh's texture space
  domain () str                          the evaluated mesh's normals domain
  li (v,) i32, cp (v,) i32               per drawn vertex: letter instance + 1 (0 on the strip), weight ring point + 1
  letter_pivot (L, 3) f32                with wobble: String to Curves' pivot of each letter
  letter_slope (L,) f64, s0 ()           with Tracking: a letter's x per unit of Character Spacing, and its rest value
  mats (s,) str                          the object's material of each slot
The scene is left as it was."""
import os

import bpy
import numpy as np

from .screentype_capture import _point, _tag


def _drawn(ob):
    """The object's evaluated mesh drawn as `_Flex.add` draws it, with the tags: (arrays, letter id per Blender vertex,
    pivot per Blender vertex or None)."""
    from .build import bake_lit as BL
    from .looks_build import look_materials
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        li, piv = _point(me, "mk_li"), _point(me, "mk_piv", 3)
        mats = [s.material.name if s.material else "" for s in ev.material_slots] or [""]
        reads = BL._reads([bpy.data.materials[m].node_tree for m in look_materials(ob)
                           if bpy.data.materials[m].use_nodes])
        data = ob.data
        texspace = (np.array(data.texspace_location), np.array(data.texspace_size))
        orco = np.array([v.co for v in data.vertices], np.float64).reshape(-1, 3)
        orco = orco if len(orco) == len(me.vertices) else None
        g = BL._geom(me, reads, len(mats), orco=orco, texspace=texspace, generated="generated" in reads)
        if g is None:
            return None, li, piv
        if orco is not None:
            raise RuntimeError(f"worldtype capture: {ob.name!r}: its base mesh gives Generated its points")
        src = np.asarray(g["src"], np.int64)
        keys = sorted(g["alias"])
        out = {"P": g["attrs"]["position"], "N": g["attrs"]["normal"], "tris": np.asarray(g["tris"], np.uint32),
               "slots": np.asarray(g["slots"], np.int64).reshape(-1, 3), "src": src, "mats": np.array(mats),
               "alias_keys": np.array(keys, dtype=str), "alias_srcs": np.array([g["alias"][k] for k in keys], dtype=str),
               "generated": np.bool_("generated" in g["attrs"]), "texspace": np.array(texspace, np.float64),
               "domain": np.array(me.normals_domain)}
        for s, a in g["named"].items():
            out[f"named:{s}"] = np.asarray(a, np.float32)
        out["li"] = li[src] if li is not None else np.zeros(len(src), np.int32)
        cp = _point(me, "mk_cp")
        out["cp"] = cp[src] if cp is not None else np.zeros(len(src), np.int32)
        return out, li, piv
    finally:
        ev.to_mesh_clear()


def _raw_x(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.zeros(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        return co.reshape(-1, 3)[:, 0].astype(np.float64)
    finally:
        ev.to_mesh_clear()


def capture_world(ob, neutral, constants):
    """The arrays of the module docstring for the object `ob`."""
    mod = next(m for m in ob.modifiers if m.type == "NODES")
    nt0 = mod.node_group
    nt = nt0.copy()
    seen = (ob.hide_viewport, ob.hide_get(), mod.show_viewport)
    try:
        ob.hide_viewport = False
        ob.hide_set(False)
        mod.show_viewport = mod.show_render                # evaluated as the bake's loop evaluates it (a render)
        if nt.animation_data:
            nt.animation_data_clear()
        for node, v in neutral.items():
            nt.nodes[node].outputs[0].default_value = float(v)
        _tag(nt, pivot=bool(constants.get("wobble")))
        mod.node_group = nt
        out, li, piv = _drawn(ob)
        if out is None:
            raise RuntimeError(f"worldtype capture: {ob.name!r} evaluates to no faces at rest")
        L = int(li.max()) if li is not None and len(li) else 0
        if piv is not None:
            out["letter_pivot"] = np.array([piv[li == j + 1][0] for j in range(L)], np.float32)
        if "Tracking" in nt.nodes and L:
            s0 = float(nt.nodes["Tracking"].outputs[0].default_value)
            x0 = _raw_x(ob)
            nt.nodes["Tracking"].outputs[0].default_value = s0 + 1.0
            x1 = _raw_x(ob)
            nt.nodes["Tracking"].outputs[0].default_value = s0
            out["letter_slope"] = np.array([(x1 - x0)[li == j + 1].mean() for j in range(L)])
            out["s0"] = np.float64(s0)
        return out
    finally:
        mod.node_group = nt0
        ob.hide_viewport, mod.show_viewport = seen[0], seen[2]
        ob.hide_set(seen[1])
        bpy.data.node_groups.remove(nt)


def capture(folder, object, tree=None, defaults=None, neutral=None, constants=None):  # noqa: A002 (the maker's key)
    out = capture_world(bpy.data.objects[object], neutral or {}, constants or {})
    np.savez(os.path.join(folder, "world.npz"), **out)
    return {"letters": int(out["li"].max(initial=0)), "vertices": int(len(out["P"]))}
