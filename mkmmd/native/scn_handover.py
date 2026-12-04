"""The stage's hand-over beside a saved native scene file (agreed with the bake's assembler, `Assemble`):

    <scene>/handover/meshes/<object name>/   mesh.json + mesh.bin: the mesh dump format 2 (mkmmd/blender/mesh_dump.py)
                                             of every mesh a stage made or changed (positions, topology, shape key
                                             blocks with their settings, attributes, material slots)
    <scene>/handover/materials.json          {material name: its lit record} of every material with one (`mat.lit`)
    <scene>/handover/handover.json           {"meshes": [object names], "materials": [names]}

A mesh made here (`scn_native.Made`) is written from its arrays; a part's mesh a stage wrote key blocks or attributes
to is its part's dump with those added."""

import json
import os

import numpy as np

DT = {np.dtype(np.float32): "<f4", np.dtype(np.uint32): "<u4", np.dtype(np.int32): "<i4", np.dtype(np.uint8): "|u1",
      np.dtype(np.int8): "|i1"}


def write(sc, path):
    """The hand-over of the native scene `sc` into `<path>/handover/`."""
    m = sc.m
    out = os.path.join(path, "handover")
    meshes, mats = [], []
    users = {}
    for r in m._doc["objects"]:
        if r["type"] == "MESH" and r["data"]:
            users.setdefault(r["data"], []).append(r["name"])
    for kind, name in sorted(sc._handed):
        if kind != "meshes":
            continue
        for ob in users.get(name, ()):
            _mesh(sc, m.objects[ob], os.path.join(out, "meshes", ob))
            meshes.append(ob)
    lit = {}
    for mat in m.materials:
        rec = mat.lit
        if rec is not None and json.dumps(rec, sort_keys=True) != sc._lit_parts.get(mat.name):   # made or changed
            lit[mat.name] = rec
            mats.append(mat.name)
    if not meshes and not mats:
        return None
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "materials.json"), "w", encoding="utf-8") as f:
        json.dump(lit, f, ensure_ascii=False)
    with open(os.path.join(out, "handover.json"), "w", encoding="utf-8") as f:
        json.dump({"meshes": meshes, "materials": mats}, f, ensure_ascii=False)
    return {"meshes": meshes, "materials": mats}


def _mesh(sc, ob, folder):
    """One mesh object's dump (format 2)."""
    me = ob.data
    g = sc.geometry(ob)
    V = np.asarray(g.vertices, np.float32)
    ls, lt, loops = (np.asarray(x) for x in (g.loop_start, g.loop_total, g.loops))
    from .scn_native import _tri_corners
    tri, tri_face = _tri_corners(V, ls, lt, loops)
    E = np.asarray(g.edges, np.int64)
    # each corner's edge: the edge from its vertex to the next corner's
    nxt = np.arange(len(loops)) + 1
    nxt[ls + lt - 1] = ls
    pair = np.sort(np.stack([loops, loops[nxt]], 1), axis=1).astype(np.int64)
    Es = np.sort(E, axis=1)                              # an edge given as (b, a) meets its corners as (a, b)
    key = Es[:, 0] * max(len(V), 1) + Es[:, 1]
    order = np.argsort(key)
    corner_edge = order[np.searchsorted(key[order], pair[:, 0] * max(len(V), 1) + pair[:, 1])]
    made = sc._made.get(me.name)
    arrays = {"position": V, "edge_verts": E.astype(np.uint32), "corner_vert": loops.astype(np.uint32),
              "corner_edge": corner_edge.astype(np.uint32),
              "face_offsets": np.concatenate([ls, [ls[-1] + lt[-1] if len(ls) else 0]]).astype(np.uint32),
              "tri_corners": tri.astype(np.uint32), "tri_face": tri_face.astype(np.uint32),
              "corner_normal": _corner_normals(V, ls, lt, loops, made)}
    start, grp, wt = g.deform                           # format 2 always has them (no weights: V+1 zeros, empty)
    arrays.update(deform_offsets=np.asarray(start, np.uint32), deform_group=np.asarray(grp, np.uint32),
                  deform_weight=np.asarray(wt, np.float32))
    attrs = []
    for n, a in g.uv.items():
        arrays[f"attr:{n}"] = np.asarray(a, np.float32)
        attrs.append({"name": n, "domain": "CORNER", "data_type": "FLOAT2", "array": f"attr:{n}"})
    arrays["attr:material_index"] = np.asarray(g.material_index, np.int32)
    attrs.append({"name": "material_index", "domain": "FACE", "data_type": "INT", "array": "attr:material_index"})
    written = made.attributes if made is not None else sc._written_attrs.get(me.name, {})
    for n, (domain, a, *kind) in {**{k: (d, a) for k, (d, a) in g.attributes.items()}, **written}.items():
        a = np.asarray(a)
        dt = (kind[0] if kind else None) or ("FLOAT" if a.ndim == 1 else {3: "FLOAT_VECTOR", 4: "FLOAT_COLOR",
                                                                            2: "FLOAT2"}[a.shape[1]])
        arrays[f"attr:{n}"] = a.astype(np.int32 if dt == "INT" else np.float32)
        attrs.append({"name": n, "domain": domain, "data_type": dt, "array": f"attr:{n}"})
    blocks = None
    if g.shape_keys:
        key = me.shape_keys
        recs = {kb.name: kb for kb in key.key_blocks} if key is not None else {}
        names = [kb.name for kb in key.key_blocks] if key is not None else list(g.shape_keys)
        arrays["shape_key_position"] = np.stack([np.asarray(g.shape_keys.get(n, V), np.float32) for n in names])
        blocks = [{"name": n, "relative_key": recs[n].relative_key.name if n in recs else names[0],
                   "mute": bool(recs[n].mute) if n in recs else False,
                   "vertex_group": recs[n].vertex_group if n in recs else ""} for n in names]
    meta = {"format": 2, "object": ob.name, "mesh": me.name, "vertices": len(V), "edges": len(E),
            "faces": len(lt), "corners": len(loops), "triangles": len(tri),
            "normals_domain": "CORNER", "has_custom_normals": bool(made is not None and made.normals is not None),
            "materials": list(g.materials), "uv_maps": list(g.uv), "uv_active": next(iter(g.uv), None),
            "uv_active_render": next(iter(g.uv), None), "shape_keys": None if blocks is None else [b["name"]
                                                                                                  for b in blocks],
            "shape_key_blocks": blocks, "vertex_groups": list(g.group_names), "attributes": attrs}
    os.makedirs(folder, exist_ok=True)
    off = 0
    spec = {}
    with open(os.path.join(folder, "mesh.bin"), "wb") as f:
        for k, a in arrays.items():
            a = np.ascontiguousarray(a)
            pad = (-off) % 16
            f.write(b"\0" * pad)
            off += pad
            spec[k] = {"offset": off, "dtype": DT[a.dtype], "shape": list(a.shape)}
            f.write(a.tobytes())
            off += a.nbytes
    meta["arrays"] = spec
    with open(os.path.join(folder, "mesh.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def _corner_normals(V, ls, lt, loops, made):
    """Corner normals: a made mesh's custom ones when given, else its area-weighted vertex normals (what the
    shell's `custom normals from its area-weighted vertex normals` are) on every corner."""
    if made is not None and made.normals is not None:
        return np.asarray(made.normals, np.float32)
    Vd = np.asarray(V, np.float64)
    P = Vd[loops]
    nxt = np.arange(len(loops)) + 1
    nxt[ls + lt - 1] = ls
    n = np.add.reduceat(np.cross(P, Vd[loops[nxt]]), ls, axis=0) if len(ls) else np.zeros((0, 3))
    vn = np.zeros_like(Vd)
    np.add.at(vn, loops, np.repeat(n, lt, axis=0) * 0.5)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    return vn[loops].astype(np.float32)
