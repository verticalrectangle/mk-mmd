"""The capture of a kinetic word for mkmmd.native.screentype: run by the part maker (mkmmd/blender/part_dump.py
`_captures`), in Blender, once per word, never in a build.

    capture(folder, object, tree, defaults, neutral, constants)    # make_text's `mk_kinetic` description as args

writes `folder/kinetic.npz` and answers {"letters", "vertices"}. The word is evaluated with every Value node at its
`neutral` value and drawn as the bake draws a screen word's frame (build/bake_lit.py `_geom`, corners merged by normal,
the world matrix applied, glTF axes):
  P, N (v, 3) f32                        drawn positions and normals
  tris (t, 3) u32, slots (s, 3) i64      triangles grouped by material slot, [[slot, first, count]]
  src (v,) i64                           each drawn vertex's Blender vertex
  attr:<name> (v, comp) f32              what the word's materials read (bake_lit `_reads`): mk_alpha, mk_tint, a UV map
  li (v,) i32                            per drawn vertex: letter instance index + 1 (0 on the strip)
  cp (v,) i32                            per drawn vertex: weight ring point + 1 (0 without weight)
  letter_pivot (L, 3) f32                with wobble: String to Curves' pivot of each letter
  letter_slope (L,) f64, s0 ()           with Tracking: a letter's x (Blender's, the tree's frame) per unit of Character
                                         Spacing, and the spacing at rest
  mats (s,) str, world (4, 4)            the object's material of each slot, its matrix_world
  quads (q, 4), quad_rows (q, 2) i64     every quad's corners (drawn vertices, loop order) and its two triangles' rows
  P_weight, weight_at (2,)               with an outline and a Weight range (`ranges`): the mesh at the range's top and
                                         the two Weights; `weight_welds` instead when the welds differ there
  reveal<c>:<array>, letters ()          with Reveal: the arrays above of the word typed to its first c letters
The scene is left as it was: the object's tree is swapped for a tagged copy while capturing, then put back and the copy
removed."""
import os

import bpy
import numpy as np


def _tag(nt, pivot):
    """On a copy of the tree: mk_li (INSTANCE, Index + 1) after Fill Curve, mk_cp on the weight ring's points, and
    mk_piv (the String to Curves pivot, INSTANCE) when `pivot`."""
    fill = next(n for n in nt.nodes if n.bl_idname == "GeometryNodeFillCurve")
    stc = next(n for n in nt.nodes if n.bl_idname == "GeometryNodeStringToCurves")
    pts = next((n for n in nt.nodes if n.bl_idname == "GeometryNodeMeshToPoints"), None)
    jobs = [("mk_li", fill.outputs[0], "INSTANCE", "INT", None)]
    if pts is not None:
        jobs.append(("mk_cp", pts.outputs[0], "POINT", "INT", None))
    if pivot:                       # the instance's own place plus its pivot: the letter's middle in the tree's frame
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        nt.links.new(nt.nodes.new("GeometryNodeInputPosition").outputs[0], add.inputs[0])
        nt.links.new(stc.outputs["Pivot Point"], add.inputs[1])
        jobs.append(("mk_piv", fill.outputs[0], "INSTANCE", "FLOAT_VECTOR", add.outputs[0]))
    for name, sock, domain, dtype, value in jobs:
        tos = [link.to_socket for link in nt.links if link.from_socket == sock]
        st = nt.nodes.new("GeometryNodeStoreNamedAttribute")
        st.data_type, st.domain = dtype, domain
        st.inputs["Name"].default_value = name
        if value is None:
            idx = nt.nodes.new("GeometryNodeInputIndex")
            add = nt.nodes.new("ShaderNodeMath")
            add.operation = "ADD"
            add.inputs[1].default_value = 1.0
            nt.links.new(idx.outputs[0], add.inputs[0])
            nt.links.new(add.outputs[0], st.inputs["Value"])
        else:
            nt.links.new(value, st.inputs["Value"])
        nt.links.new(sock, st.inputs["Geometry"])
        for t in tos:
            nt.links.new(st.outputs[0], t)


def _point(me, key, comp=1):
    at = me.attributes.get(key)
    if at is None or at.domain != "POINT":
        return None
    arr = np.zeros(len(me.vertices) * comp, np.float32 if at.data_type != "INT" else np.int32)
    at.data.foreach_get("vector" if comp == 3 else "value", arr)
    return arr.reshape(-1, comp) if comp > 1 else arr


def _evaluated(ob, draw):
    """The object's evaluated mesh: drawn (bake_lit `_geom`) when `draw`, else its raw positions (Blender's axes, the
    tree's own frame) and the letters' ids. Answers (arrays, letter id per raw vertex, pivot per raw vertex or None)."""
    from .build import bake_lit as BL
    from .looks_build import look_materials
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        li = _point(me, "mk_li")
        piv = _point(me, "mk_piv", 3)
        if not draw:
            co = np.zeros(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            return {"co": co.reshape(-1, 3)}, li, piv
        mats = [s.material.name if s.material else "" for s in ev.material_slots] or [""]
        reads = BL._reads([bpy.data.materials[m].node_tree for m in look_materials(ob)
                           if bpy.data.materials[m].use_nodes])
        g = BL._geom(me, reads, len(mats), world=np.array(ev.matrix_world), generated="generated" in reads, merge=True)
        if g is None:
            return None, li, piv
        src = np.asarray(g["src"], np.int64)
        out = {"P": g["attrs"]["position"], "N": g["attrs"]["normal"], "tris": np.asarray(g["tris"], np.uint32),
               "slots": np.asarray(g["slots"], np.int64).reshape(-1, 3), "src": src, "mats": np.array(mats),
               "world": np.array(ev.matrix_world, np.float64)}
        for key, s in g["alias"].items():
            out[key] = np.asarray(g["named"][s], np.float32)
        if "generated" in g["attrs"]:
            out["generated"] = g["attrs"]["generated"]
        out["li"] = li[src] if li is not None else np.zeros(len(src), np.int32)
        cp = _point(me, "mk_cp")
        out["cp"] = cp[src] if cp is not None else np.zeros(len(src), np.int32)
        # every quad: its corners' drawn vertices in loop order and the rows of its two drawn triangles (Blender splits
        # a quad along one diagonal or the other as its shape changes: mkmmd.native.screentype `split_quads`)
        tot = np.zeros(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_total", tot)
        start = np.zeros(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", start)
        cpoly = np.repeat(np.arange(len(tot)), tot)
        tpoly = cpoly[np.asarray(g["tri_loops"])[:, 0]]
        quads = np.flatnonzero(tot == 4)
        rows = np.argsort(tpoly, kind="stable")[np.searchsorted(np.sort(tpoly, kind="stable"), quads)[:, None]
                                                + np.arange(2)[None]]
        out["quads"] = np.asarray(g["corner"])[start[quads][:, None] + np.arange(4)[None]].astype(np.int64)
        out["quad_rows"] = rows.astype(np.int64)
        return out, li, piv
    finally:
        ev.to_mesh_clear()


def capture_kinetic(ob, neutral, constants, ranges=None):
    """The arrays of the module docstring for the object `ob`."""
    mod = next(m for m in ob.modifiers if m.type == "NODES")
    nt0 = mod.node_group
    nt = nt0.copy()
    seen = (ob.hide_viewport, ob.hide_get(), mod.show_viewport)
    try:
        ob.hide_viewport = False                      # evaluated whatever the part's visibility (put back after)
        ob.hide_set(False)
        mod.show_viewport = True
        if nt.animation_data:
            nt.animation_data_clear()
        for node, v in neutral.items():
            nt.nodes[node].outputs[0].default_value = float(v)
        _tag(nt, pivot=bool(constants.get("wobble")))
        mod.node_group = nt
        out, li, piv = _evaluated(ob, True)
        if out is None:
            raise RuntimeError(f"screentype capture: {ob.name!r} evaluates to no faces at rest")
        L = int(li.max()) if li is not None and len(li) else 0
        if piv is not None:
            out["letter_pivot"] = np.array([piv[li == j + 1][0] for j in range(L)], np.float32)
        if "Tracking" in nt.nodes and L:
            s0 = float(nt.nodes["Tracking"].outputs[0].default_value)
            raw0, _, _ = _evaluated(ob, False)
            nt.nodes["Tracking"].outputs[0].default_value = s0 + 1.0
            raw1, _, _ = _evaluated(ob, False)
            nt.nodes["Tracking"].outputs[0].default_value = s0
            d = raw1["co"][:, 0].astype(np.float64) - raw0["co"][:, 0]
            out["letter_slope"] = np.array([d[li == j + 1].mean() for j in range(L)])
            out["s0"] = np.float64(s0)
        _weighted(ob, nt, out, constants, ranges)
        if "Reveal" in nt.nodes and L > 1:
            # the typewriter: the word with its first c letters (Reveal (c - 1) / (L - 1): scn_ext_type._reveal), each
            # count a rest mesh of its own (the outline is grown round the letters shown)
            for c in range(1, L):
                nt.nodes["Reveal"].outputs[0].default_value = (c - 1) / (L - 1)
                got, _, _ = _evaluated(ob, True)
                if got is None:
                    continue
                _weighted(ob, nt, got, constants, ranges)
                out.update({f"reveal{c}:{k}": v for k, v in got.items() if k not in ("mats", "world")})
            nt.nodes["Reveal"].outputs[0].default_value = float(neutral.get("Reveal", 1.0))
            out["letters"] = np.int64(L)
        return out
    finally:
        mod.node_group = nt0
        ob.hide_viewport, mod.show_viewport = seen[0], seen[2]
        ob.hide_set(seen[1])
        bpy.data.node_groups.remove(nt)


def _weighted(ob, nt, out, constants, ranges):
    """With an outline and a keyed Weight: `out`'s mesh at the top of the Weight range (P_weight, weight_at), the
    outline's reach being Weight + width (every outline point moves on its own line as Weight changes); when its welds
    (vertex or triangle count) differ there, `weight_welds` instead and the native bake refuses the word."""
    if "Weight" not in nt.nodes or not constants.get("outline") or not (ranges or {}).get("Weight"):
        return
    w0 = float(nt.nodes["Weight"].outputs[0].default_value)
    top = float(max(ranges["Weight"]))
    nt.nodes["Weight"].outputs[0].default_value = top
    moved, _, _ = _evaluated(ob, True)
    nt.nodes["Weight"].outputs[0].default_value = w0
    if moved is not None and moved["P"].shape == out["P"].shape and moved["tris"].shape == out["tris"].shape:
        out["P_weight"] = moved["P"]
        out["weight_at"] = np.array([w0, top], np.float64)
    else:
        out["weight_welds"] = np.array([len(out["P"]), 0 if moved is None else len(moved["P"])])


def capture(folder, object, tree=None, defaults=None, neutral=None, constants=None, ranges=None):  # noqa: A002
    out = capture_kinetic(bpy.data.objects[object], neutral or {}, constants or {}, ranges)
    np.savez(os.path.join(folder, "kinetic.npz"), **out)
    return {"letters": int(out["li"].max(initial=0)), "vertices": int(len(out["P"]))}
