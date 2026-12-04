"""A mesh's static data as the native build reads it (docs/native_build.md, "Meshes").

    bl -b SCENE.blend --python mkmmd/blender/mesh_dump.py -- OBJECT OUT

or, inside Blender, `mesh_dump.dump(mesh_object, OUT)`. OUT is a folder; it gets `mesh.json` (the structure) and
`mesh.bin` (raw little-endian arrays, each at a 16-byte aligned byte offset), the arrays named in `mesh.json`'s
`arrays` as `{offset, dtype, shape}` (dtype numpy's: `<f4`, `<u4`, `<i4`, `<i2`, `|u1`, `|i1`).

The mesh is the object's own data (`object.data`, not evaluated: no modifier, no shape key applied):

- `position` f32 [V, 3]; `edge_verts` u32 [E, 2]; `corner_vert`, `corner_edge` u32 [L]; `face_offsets` u32 [F + 1]
  (face f's corners are `face_offsets[f] .. face_offsets[f + 1]`);
- `tri_corners` u32 [T, 3] and `tri_face` u32 [T]: Blender's triangulation (`loop_triangles`) of these positions
  (a quad's diagonal, an n-gon's fill depend on the positions: a deformed mesh is triangulated again);
- `corner_normal` f32 [L, 3]: Blender's corner normals of these positions (custom normals included);
- with custom normals, `probe_position` f32 [K, V, 3] and `probe_corner_normal` f32 [K, L, 3]: K shapes of the mesh
  (each vertex moved a tenth of its shortest edge at random, seeded) and Blender's corner normals on them, from which
  a reader recovers the stored custom normals where the rest shape is ill conditioned (`probes`);
- `deform_offsets` u32 [V + 1], `deform_group` u32 [N], `deform_weight` f32 [N]: the vertex groups' weights as the
  mesh stores them (vertex v's entries are `deform_offsets[v] .. deform_offsets[v + 1]`, in its own order, which is
  the order Blender sums them in; `deform_group` indexes `vertex_groups`; an entry naming no group of the object is
  left out);
- with shape keys, `shape_key_position` f32 [K, V, 3]: each block's vertex positions, in block order (the blocks'
  settings are the scene file's);
- every attribute that is not internal (a name not starting with "."), in `attributes`: name, domain (POINT, EDGE,
  FACE, CORNER), data type and its array `attr:NAME` ([n] or [n, comp]: FLOAT f32, INT i32, INT8 i8, BOOLEAN u8,
  FLOAT2 f32 2, INT32_2D i32 2, FLOAT_VECTOR f32 3, FLOAT_COLOR and BYTE_COLOR f32 4 (scene linear), QUATERNION f32 4,
  FLOAT4X4 f32 16 row-major). `sharp_edge`, `sharp_face`, `material_index` and UV maps are among them.

The JSON beside: counts, `normals_domain`, `has_custom_normals`, `auto_texspace`, `texspace_location`,
`texspace_size`, the material slots' names, the UV maps (`uv_maps`, `uv_active`, `uv_active_render`), colour
attributes (`color_active`, `color_default`), the shape keys' block names (`shape_keys`, null without), the vertex
groups' names. `format` 2 (format 1: weights dense as `vertex_group_weight` f32 [G, V], no shape key positions).
"""

import json
import os
import sys

import bpy
import numpy as np

FORMAT = 2

TYPES = {
    "FLOAT": ("<f4", 1, "value"),
    "INT": ("<i4", 1, "value"),
    "INT8": ("|i1", 1, "value"),
    "BOOLEAN": ("|u1", 1, "value"),
    "FLOAT2": ("<f4", 2, "vector"),
    "INT32_2D": ("<i4", 2, "value"),
    "FLOAT_VECTOR": ("<f4", 3, "vector"),
    "FLOAT_COLOR": ("<f4", 4, "color"),
    "BYTE_COLOR": ("<f4", 4, "color"),
    "QUATERNION": ("<f4", 4, "value"),
    "FLOAT4X4": ("<f4", 16, "value"),
}
# The dtype foreach_get fills (then cast to the file's).
GET = {"<f4": np.float32, "<i4": np.int32, "|i1": np.int32, "|u1": bool}


class Blob:
    def __init__(self, path):
        self.fh, self.size, self.arrays = open(path, "wb"), 0, {}

    def put(self, name, a, dtype):
        a = np.ascontiguousarray(a, dtype)
        pad = -self.size % 16
        self.fh.write(b"\0" * pad)
        self.size += pad
        self.arrays[name] = {"offset": self.size, "dtype": dtype, "shape": list(a.shape)}
        self.fh.write(a.tobytes())
        self.size += a.nbytes

    def close(self):
        self.fh.close()


def get(coll, prop, n, comp, dtype):
    a = np.empty(n * comp, dtype)
    coll.foreach_get(prop, a)
    return a.reshape(n, comp) if comp > 1 else a

def probes(me, count=2, seed=0):
    """A mesh with custom normals: `count` shapes of it, each vertex moved by a tenth of its shortest edge in a
    random direction, and Blender's corner normals on each. A native reader recovers the stored custom normals from
    a shape where its own fans are well conditioned (at rest, a straight run of boundary edges makes a fan's span
    half a turn, and Blender's 32-bit rounding there is not reproducible)."""
    nv, ne, nl = len(me.vertices), len(me.edges), len(me.loops)
    co = get(me.vertices, "co", nv, 3, np.float32).astype(np.float64)
    ev = get(me.edges, "vertices", ne, 2, np.int32)
    length = np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)
    short = np.full(nv, np.inf)
    np.minimum.at(short, ev[:, 0], length)
    np.minimum.at(short, ev[:, 1], length)
    short[~np.isfinite(short)] = 0.0
    rng = np.random.default_rng(seed)
    shape = me.copy()
    positions, normals = [], []
    try:
        for _ in range(count):
            p = co + rng.normal(size=co.shape) * (0.1 * short)[:, None]
            shape.vertices.foreach_set("co", p.astype(np.float32).ravel())
            shape.update()
            positions.append(get(shape.vertices, "co", nv, 3, np.float32))
            normals.append(get(shape.corner_normals, "vector", nl, 3, np.float32))
    finally:
        bpy.data.meshes.remove(shape)
    return np.array(positions), np.array(normals)


def dump(ob, out):
    """Write the static data of mesh object `ob` to the folder `out`; returns `mesh.json`'s path."""
    me = ob.data
    if ob.type != "MESH":
        raise TypeError(f"object '{ob.name}' is a {ob.type}, not a mesh")
    os.makedirs(out, exist_ok=True)
    nv, ne, nf, nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    blob = Blob(os.path.join(out, "mesh.bin"))
    blob.put("position", get(me.vertices, "co", nv, 3, np.float32), "<f4")
    blob.put("edge_verts", get(me.edges, "vertices", ne, 2, np.int32), "<u4")
    blob.put("corner_vert", get(me.loops, "vertex_index", nl, 1, np.int32), "<u4")
    blob.put("corner_edge", get(me.loops, "edge_index", nl, 1, np.int32), "<u4")
    start = get(me.polygons, "loop_start", nf, 1, np.int32)
    blob.put("face_offsets", np.append(start, nl), "<u4")
    blob.put("tri_corners", get(me.loop_triangles, "loops", nt, 3, np.int32), "<u4")
    blob.put("tri_face", get(me.loop_triangles, "polygon_index", nt, 1, np.int32), "<u4")
    blob.put("corner_normal", get(me.corner_normals, "vector", nl, 3, np.float32), "<f4")
    if me.has_custom_normals:
        probe_position, probe_normal = probes(me)
        blob.put("probe_position", probe_position, "<f4")
        blob.put("probe_corner_normal", probe_normal, "<f4")
    groups = [g.name for g in ob.vertex_groups]
    offsets, index, weight = [0], [], []
    for v in me.vertices:                                  # static, once: no bulk getter for deform weights
        for e in v.groups:
            if e.group < len(groups):
                index.append(e.group)
                weight.append(e.weight)
        offsets.append(len(index))
    blob.put("deform_offsets", np.array(offsets), "<u4")
    blob.put("deform_group", np.array(index, np.int64), "<u4")
    blob.put("deform_weight", np.array(weight, np.float32), "<f4")
    if me.shape_keys:
        blocks = me.shape_keys.key_blocks
        blob.put("shape_key_position", np.array([get(k.data, "co", nv, 3, np.float32) for k in blocks]).reshape(
            len(blocks), nv, 3), "<f4")
    sizes = {"POINT": nv, "EDGE": ne, "FACE": nf, "CORNER": nl}
    attributes = []
    for a in me.attributes:
        if a.name.startswith(".") or a.name == "position":
            continue
        if a.data_type not in TYPES or a.domain not in sizes:
            raise ValueError(f"mesh '{me.name}': attribute '{a.name}' of type {a.data_type} on {a.domain}: not dumped")
        dtype, comp, prop = TYPES[a.data_type]
        n = sizes[a.domain]
        arr = get(a.data, prop, n, comp, GET[dtype])
        key = f"attr:{a.name}"
        blob.put(key, arr, dtype)
        attributes.append({"name": a.name, "domain": a.domain, "data_type": a.data_type, "array": key})
    blob.close()
    uv = me.uv_layers
    doc = {
        "format": FORMAT,
        "blender": bpy.app.version_string,
        "file": bpy.data.filepath,
        "object": ob.name,
        "mesh": me.name,
        "vertices": nv,
        "edges": ne,
        "faces": nf,
        "corners": nl,
        "triangles": nt,
        "normals_domain": me.normals_domain,
        "has_custom_normals": me.has_custom_normals,
        "auto_texspace": me.use_auto_texspace,
        "texspace_location": list(me.texspace_location),
        "texspace_size": list(me.texspace_size),
        "materials": [s.material.name if s.material else None for s in ob.material_slots],
        "uv_maps": [u.name for u in uv],
        "uv_active": uv.active.name if uv.active else None,
        "uv_active_render": next((u.name for u in uv if u.active_render), None),
        "color_active": me.color_attributes.active_color_name or None,
        "color_default": me.color_attributes.default_color_name or None,
        "shape_keys": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else None,
        "vertex_groups": groups,
        "attributes": attributes,
        "arrays": blob.arrays,
    }
    path = os.path.join(out, "mesh.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
    return path


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) != 2:
        sys.exit("usage: bl -b SCENE.blend --python mesh_dump.py -- OBJECT OUT")
    dump(bpy.data.objects[argv[0]], argv[1])
