"""Cases for mkr-rig's `meshcache` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python meshcache_cases.py -- OUTDIR

Small meshes (a smooth UV sphere, the same flat, a cube with sharp edges, flat faces and a hole, a cylinder with n-gon
caps, a grid with a fin on one edge (an edge of three faces), custom normals on a closed, an open and a split mesh)
played by a Mesh Cache modifier from point caches this script writes (PC2, and MDD), deformed far enough that quads
fold. Per case (`case_<name>.json`): the modifier as the scene file dumps it (`scene_dump.modifier`), the scene's fps,
the cache file and the base mesh's folder (`mesh_<mesh>/`, written by `mkmmd/blender/mesh_dump.py`), and per frame the
scene frame (fractional frames through `frame_set`'s subframe), the animated `eval_*` value set before it, and what
Blender evaluates: the mesh's vertex positions, corner normals and `loop_triangles` corners, from
`object.evaluated_get(depsgraph).to_mesh()`.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py meshcache` after it.
"""

import json
import math
import os
import struct
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "mkmmd", "blender"))
import mesh_dump  # noqa: E402
import scene_dump  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261204)
SAMPLES = 9


def g9(a):
    return [float(f"{x:.9g}") for x in np.asarray(a, np.float64).ravel()]


# ----------------------------------------------------------------------------------------------------------- meshes
def from_bm(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def sphere(name, smooth=True, segments=8, rings=5):
    """A UV sphere: quads round, triangle fans at the poles (built here: bmesh's own sphere is not in the same
    order from run to run)."""
    co = [(0.0, 0.0, 1.0)]
    for i in range(1, rings):
        z, r = math.cos(math.pi * i / rings), math.sin(math.pi * i / rings)
        co += [(r * math.cos(2 * math.pi * j / segments), r * math.sin(2 * math.pi * j / segments), z)
               for j in range(segments)]
    co.append((0.0, 0.0, -1.0))
    ring = lambda i, j: 1 + (i - 1) * segments + j % segments
    faces = [(0, ring(1, j), ring(1, j + 1)) for j in range(segments)]
    faces += [(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1))
              for i in range(1, rings - 1) for j in range(segments)]
    faces += [(len(co) - 1, ring(rings - 1, j + 1), ring(rings - 1, j)) for j in range(segments)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(co, [], faces)
    me.update()
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    return me


def mixed(name):
    """A subdivided cube: an edge loop sharp, three faces flat, one face gone (an open boundary)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bm.faces.ensure_lookup_table()
    bm.faces.remove(bm.faces[5])
    me = from_bm(name, bm)
    n = len(me.polygons)
    me.polygons.foreach_set("use_smooth", [i not in (2, 7, 11) for i in range(n)])
    co = np.array([v.co for v in me.vertices])
    sharp = [abs(co[a][2]) < 1e-6 and abs(co[b][2]) < 1e-6 for a, b in (e.vertices for e in me.edges)]
    me.attributes.new("sharp_edge", "BOOLEAN", "EDGE").data.foreach_set("value", sharp)
    return me


def ngon(name):
    """A cone frustum of 7 sides: quads round, heptagon caps (one cap flat), a pentagon cut into the side."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=7, radius1=1.0, radius2=0.6, depth=1.5)
    side = [f for f in bm.faces if len(f.verts) == 4][0]
    bmesh.ops.poke(bm, faces=[side])
    me = from_bm(name, bm)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    caps = [p.index for p in me.polygons if len(p.vertices) == 7]
    me.polygons[caps[0]].use_smooth = False
    return me


def fin(name):
    """A 4 x 3 grid with a quad standing on one inner edge: that edge has three faces."""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=3, size=1.0)
    bm.verts.ensure_lookup_table()
    edge = next(e for e in bm.edges if not e.is_boundary and abs(e.verts[0].co.y - e.verts[1].co.y) < 1e-6)
    a, b = edge.verts
    up = Vector((0.0, 0.0, 0.8))
    c = bm.verts.new(b.co + up)
    d = bm.verts.new(a.co + up)
    bm.faces.new((a, b, c, d))
    me = from_bm(name, bm)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def grid(name):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=5, y_segments=4, size=1.0)
    for v in bm.verts:
        v.co.z = 0.3 * math.sin(2.0 * v.co.x) * math.cos(1.5 * v.co.y)
    me = from_bm(name, bm)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def tilt_custom(me, rng, least=0.05, most=0.5):
    """Custom normals: each vertex's normal turned by `least` to `most` radians in a random direction."""
    me.update()
    vn = np.array([v.normal for v in me.vertices])
    r = rng.normal(size=vn.shape)
    r -= vn * np.einsum("ij,ij->i", r, vn)[:, None]
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    a = rng.uniform(least, most, len(vn))[:, None]
    me.normals_split_custom_set_from_vertices((np.cos(a) * vn + np.sin(a) * r).tolist())
    return me


def keyed(me):
    """Shape keys: a basis and one key at 0.6."""
    ob = bpy.data.objects.new("tmp_keys", me)
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="Lift")
    for i, p in enumerate(k.data):
        p.co.z += 0.2 * (i % 3)
    k.value = 0.6
    bpy.data.objects.remove(ob)
    return me


# ------------------------------------------------------------------------------------------------------- the caches
def frames_for(me, rng, fold=True):
    """SAMPLES shapes of the mesh: turned, waved, jittered; on odd samples a few vertices thrown far (quads fold)."""
    co = np.array([v.co for v in me.vertices], np.float64)
    out = []
    for i in range(SAMPLES):
        t = i / (SAMPLES - 1)
        a = 0.6 * t
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        X = co @ R.T + 0.25 * np.sin(1.7 * co[:, [1, 2, 0]] + 3.0 * t) + rng.normal(0, 0.03, co.shape)
        X += np.array([0.5 * t, -0.2 * t, 0.1])
        if fold and i % 2 == 1:
            k = rng.choice(len(co), max(1, len(co) // 8), replace=False)
            X[k] += rng.normal(0, 0.6, (len(k), 3))
        out.append(X)
    return np.array(out, np.float32)


def write_pc2(path, X, start=0.0, rate=1.0):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, X.shape[1], start, rate, X.shape[0]))
        fh.write(np.ascontiguousarray(X, "<f4").tobytes())


def write_mdd(path, X, times):
    with open(path, "wb") as fh:
        fh.write(struct.pack(">ii", X.shape[0], X.shape[1]))
        fh.write(np.asarray(times, ">f4").tobytes())
        fh.write(np.ascontiguousarray(X, ">f4").tobytes())


# -------------------------------------------------------------------------------------------------------- the cases
def evaluate(ob, frames, evals, attr):
    scene = bpy.context.scene
    mod = ob.modifiers[0]
    rows = []
    for f, e in zip(frames, evals):
        if attr is not None:
            setattr(mod, attr, e)
        whole = math.floor(f)
        scene.frame_set(int(whole), subframe=f - whole)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        nv, nl, nt = len(me.vertices), len(me.loops), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", cn)
        tl = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        rows.append({"frame": f, "eval": e, "normals_domain": me.normals_domain, "positions": g9(co),
                     "corner_normals": g9(cn), "tri_corners": tl.tolist()})
        ev.to_mesh_clear()
    return rows


def case(name, me, cache, settings, frames, evals=None, attr=None, groups=None, fps=(24, 1.0)):
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = fps
    mesh_dir = os.path.join(OUT, f"mesh_{me.name}")
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    if groups:
        for gname, w in groups.items():
            vg = ob.vertex_groups.new(name=gname)
            for i, x in enumerate(w):
                if x is not None:
                    vg.add([i], float(x), "REPLACE")
    if not os.path.exists(mesh_dir):
        mesh_dump.dump(ob, mesh_dir)
    mod = ob.modifiers.new("cache", "MESH_CACHE")
    mod.filepath = os.path.join(OUT, cache)
    mod.cache_format = "MDD" if cache.endswith(".mdd") else "PC2"
    for k, v in settings.items():
        setattr(mod, k, v)
    evals = evals or [None] * len(frames)
    rows = evaluate(ob, frames, evals, attr)
    dumped = scene_dump.modifier(mod)
    dumped["props"]["filepath"] = cache
    dumped["file"] = cache
    doc = {"name": name, "mesh": f"mesh_{me.name}", "cache": cache, "fps": fps[0], "fps_base": fps[1],
           "modifier": dumped, "animated": attr, "frames": rows}
    with open(os.path.join(OUT, f"case_{name}.json"), "w") as fh:
        json.dump(doc, fh)
    bpy.data.objects.remove(ob)
    print("case", name, len(rows))


def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    rng = RNG
    meshes = {
        "smooth": sphere("smooth"),
        "flat": sphere("flat", smooth=False),
        "mixed": mixed("mixed"),
        "ngon": ngon("ngon"),
        "fin": fin("fin"),
        "custom": tilt_custom(sphere("custom"), rng),
        "custom_open": tilt_custom(grid("custom_open"), rng),
        "custom_far": tilt_custom(sphere("custom_far"), rng, least=1.2, most=2.9),
        "custom_mixed": tilt_custom(mixed("custom_mixed"), rng),
        "keyed": keyed(sphere("keyed")),
        "weighted": sphere("weighted"),
    }
    X = {}
    for n, me in meshes.items():
        X[n] = frames_for(me, rng)
        write_pc2(os.path.join(OUT, f"{n}.pc2"), X[n])
    s = X["smooth"]
    write_pc2(os.path.join(OUT, "smooth_head.pc2"), s, start=2.0, rate=0.5)
    write_mdd(os.path.join(OUT, "smooth.mdd"), s, [0.25 * i + 0.1 for i in range(SAMPLES)])
    ax = s[:, :, [2, 0, 1]] * np.array([-1.0, 1.0, 1.0], np.float32)    # the shapes in other axes
    write_pc2(os.path.join(OUT, "smooth_axes.pc2"), np.ascontiguousarray(ax))

    plain = dict(play_mode="SCENE", time_mode="FRAME", frame_start=1.0, frame_scale=1.0, interpolation="LINEAR")
    walk = [-3.0, 0.0, 1.0, 1.25, 2.0, 3.5, 4.0, 5.75, 8.0, 9.0, 9.5, 10.0, 14.0]
    sm = meshes["smooth"]
    case("scene_linear", sm, "smooth.pc2", dict(plain, frame_start=3.0), [-2.0, 1.0, 3.0, 3.25, 4.0, 5.5, 7.0, 9.75,
                                                                         10.0, 11.0, 11.5, 14.0, 20.0])
    case("scene_none_half", sm, "smooth.pc2", dict(plain, frame_start=2.5, frame_scale=0.5, interpolation="NONE"),
         [0.0, 2.5, 3.0, 3.4, 3.6, 4.5, 5.25, 6.75, 9.0, 13.5, 18.5, 19.0, 21.0, 30.0])
    case("scene_linear_half", sm, "smooth.pc2", dict(plain, frame_start=-1.5, frame_scale=0.5),
         [-4.0, -1.5, -0.9, 0.0, 1.3, 2.5, 5.0, 7.7, 12.0, 14.5, 15.0, 20.0])
    case("scene_scale2", sm, "smooth.pc2", dict(plain, frame_start=2.0, frame_scale=2.0),
         [0.0, 2.0, 2.25, 3.1, 4.0, 5.5, 6.0, 6.2, 7.0, 9.0])
    case("pc2_header", sm, "smooth_head.pc2", dict(plain), walk)
    case("pc2_header_time", sm, "smooth_head.pc2", dict(plain, play_mode="CUSTOM", time_mode="TIME"), [1.0] * 13,
         [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 400.0], "eval_time", fps=(30, 1.001))
    case("pc2_header_factor", sm, "smooth_head.pc2", dict(plain, play_mode="CUSTOM", time_mode="FACTOR"), [1.0] * 8,
         [-0.1, 0.0, 0.1, 0.3, 0.5, 0.75, 0.95, 1.2], "eval_factor")
    case("time_mode", sm, "smooth.pc2", dict(plain, time_mode="TIME", frame_start=0.1, frame_scale=1.5),
         [-5.0, 0.0, 1.0, 5.0, 24.0, 48.0, 100.0, 200.0, 400.0, 1000.0, 2000.0, 5000.0], fps=(24, 1.001))
    case("factor_mode", sm, "smooth.pc2", dict(plain, time_mode="FACTOR", frame_start=0.05, frame_scale=0.5),
         [-5.0, 0.0, 1.0, 2.0, 5.0, 10.0, 24.0, 48.0, 100.0, 1000.0], fps=(24, 1.0))
    case("mdd_time_scene", sm, "smooth.mdd", dict(plain, time_mode="TIME", frame_start=0.05, frame_scale=2.0),
         [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0], fps=(10, 1.0))
    case("mdd_factor_scene", sm, "smooth.mdd", dict(plain, time_mode="FACTOR", frame_start=0.0, frame_scale=0.1),
         [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0], fps=(10, 1.0))
    case("custom_frame_mdd", sm, "smooth.mdd", dict(plain, play_mode="CUSTOM"), [1.0] * 6,
         [-1.0, 0.0, 1.5, 4.25, 8.0, 9.0], "eval_frame")
    case("custom_factor_mdd", sm, "smooth.mdd", dict(plain, play_mode="CUSTOM", time_mode="FACTOR"), [1.0] * 8,
         [-0.1, 0.0, 0.1, 0.3, 0.5, 0.75, 0.95, 1.2], "eval_factor")
    none = dict(plain, play_mode="CUSTOM", interpolation="NONE")
    case("time_none", sm, "smooth.pc2", dict(none, time_mode="TIME"), [1.0] * 8,
         [0.0, 0.3, 0.5, 0.7, 1.9, 2.1, 5.0, 9.0], "eval_time", fps=(4, 1.0))
    case("factor_none", sm, "smooth.pc2", dict(none, time_mode="FACTOR"), [1.0] * 8,
         [0.0, 0.04, 0.06, 0.15, 0.17, 0.5, 0.94, 1.0], "eval_factor")
    case("mdd_time_none", sm, "smooth.mdd", dict(none, time_mode="TIME"), [1.0] * 8,
         [0.0, 0.2, 0.22, 0.23, 0.5, 1.0, 1.98, 3.0], "eval_time")
    case("mdd_frame_none", sm, "smooth.mdd", dict(none), [1.0] * 6, [0.0, 0.49, 0.5, 2.5, 3.51, 9.0], "eval_frame")
    case("custom_frame", sm, "smooth.pc2", dict(plain, play_mode="CUSTOM", frame_start=3.0, frame_scale=2.0),
         [1.0] * 10, [-1.0, 0.0, 0.5, 1.0, 2.3, 4.0, 7.75, 8.0, 8.5, 12.0], "eval_frame")
    case("custom_frame_none", sm, "smooth.pc2", dict(plain, play_mode="CUSTOM", interpolation="NONE"),
         [1.0] * 8, [0.0, 0.4, 0.5, 0.6, 2.5, 3.5, 7.9, 8.2], "eval_frame")
    case("custom_time", sm, "smooth.pc2", dict(plain, play_mode="CUSTOM", time_mode="TIME"), [1.0] * 9,
         [-0.1, 0.0, 0.03, 0.1, 0.17, 0.2, 0.31, 0.5, 1.0], "eval_time", fps=(25, 1.0))
    case("custom_time_mdd", sm, "smooth.mdd", dict(plain, play_mode="CUSTOM", time_mode="TIME"), [1.0] * 10,
         [0.0, 0.1, 0.2, 0.35, 0.6, 1.0, 1.5, 2.0, 2.1, 3.0], "eval_time", fps=(25, 1.0))
    case("custom_factor", sm, "smooth.pc2", dict(plain, play_mode="CUSTOM", time_mode="FACTOR"), [1.0] * 10,
         [-0.2, 0.0, 0.1, 0.125, 0.33, 0.5, 0.77, 0.9, 1.0, 1.3], "eval_factor")
    case("mdd", sm, "smooth.mdd", dict(plain, frame_start=2.0), walk)
    case("mdd_time", sm, "smooth.mdd", dict(plain, time_mode="TIME"), walk, fps=(10, 1.0))
    case("factor04", sm, "smooth.pc2", dict(plain, factor=0.4), walk)
    case("integrate", sm, "smooth.pc2", dict(plain, deform_mode="INTEGRATE"), walk)
    case("integrate_keys", meshes["keyed"], "keyed.pc2", dict(plain, deform_mode="INTEGRATE"), [2.0, 5.5])
    case("keys_overwrite", meshes["keyed"], "keyed.pc2", dict(plain), [2.0, 5.5, 7.0])
    w = [None if i % 4 == 0 else round(float(rng.uniform(0, 1)), 3) for i in range(len(meshes["weighted"].vertices))]
    case("vgroup", meshes["weighted"], "weighted.pc2", dict(plain, factor=0.7, vertex_group="w"), walk, groups={"w": w})
    case("vgroup_invert", meshes["weighted"], "weighted.pc2",
         dict(plain, vertex_group="w", invert_vertex_group=True), walk, groups={"w": w})
    case("axes", sm, "smooth_axes.pc2", dict(plain, forward_axis="NEG_X", up_axis="POS_Y"), walk)
    case("axes_flip", sm, "smooth_axes.pc2", dict(plain, forward_axis="POS_Z", up_axis="NEG_X", flip_axis={"X", "Z"}),
         walk)
    case("flip", sm, "smooth.pc2", dict(plain, flip_axis={"Y"}), walk)
    for n in ("smooth", "flat", "mixed", "ngon", "fin", "custom", "custom_open", "custom_mixed", "custom_far"):
        case(f"normals_{n}", meshes[n], f"{n}.pc2", dict(plain), [1.0, 1.5, 2.0, 3.0, 3.3, 4.0, 5.0, 6.0, 7.0, 7.6,
                                                                   8.0, 9.0])


main()
