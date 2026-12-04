"""bake: the built scene for the site's scene viewer and mk's own renderers (docs/design.md: The site, Rendering, The
bake), written beside the .blend as <name>.bake/ (`mk build --bake` bakes a saved scene again without building it).
Version 5: what versions 4 had, and the `lit` section the GPU renderer mkr draws the lit frames from (bake_lit.py):

  scene.glb   every mesh the clip shows as Blender's glTF exporter writes it, with its skin (its armature's bones are the
              joints) and its shape keys as morph targets, MMD materials as their base texture and alpha; no animation.
              Left out: a mesh hidden on every frame of the clip, and one baked frame by frame (`frames` below)
  bake.json   the clip (fps, frame0, frames, outputs, the cut per output, the shot table, the freezes), what bake.bin holds
              where (offsets in floats; a fisheye camera's lens as `fisheye`: projection, lens mm, field radians, from
              mkmmd.core.fisheye: mk's renderer leaves its shots to Blender, the site draws no shot through it), and
              what the vector look needs to be drawn without Blender:
              objects    every object a look sorts (mkmmd.blender.styles.look_objects), in the scene's order: its pattern
                         record (collections, truthy properties), whether it is type (the text stage's), whether it is
                         soft (a Transparent shader in one of its materials: a silhouette's soft accent), its materials as
                         a look numbers them, whether it casts Workbench's shadow, and `baked`: "glb", "by_frame" or null
                         (`why`), with the frame ranges [k0, k1) it renders in
              blocks     what Workbench draws that no look hides and the bake cannot hold (collection instances, volumes,
                         grease pencil, particle instances), with their frame ranges
              materials  per material of the objects: its viewport alpha and colour (linear) and the texture Workbench's
                         Texture colour draws for it: "glb" (the glb's base texture), "none" (the viewport colour) or
                         "other", with that image's name, alpha cutoff, premultiplied alpha and colour space and the
                         node's filtering
              by_frame   the objects the glb cannot carry (curves, meshes with modifiers besides the armature) as Blender
                         evaluates them: geometries [vertices offset, count, triangles offset, count], and the geometry
                         on each frame (-1: hidden); an unchanged geometry is not stored again
              rings      the shots stage's ring table, and per ring with a point centre the offset of that point on each
                         frame (NaN where the ring is not live or its expression failed: `errors`)
              workbench  the studio light of the scene's shading (four lights as stored: use, direction, diffuse colour,
                         wrap), its ambient and rotation, and whether back faces are culled
              screen     how many screen type objects the scene has (their layers are Blender's to draw)
              looks      what the looks read: `tints`, per (object, prop) pair a silhouette's background layer follows,
                         that custom property on each frame (offset; 0 for a missing object or property, as styles.Looks
                         reads it), and `lut`, the Standard view their passes are saved through, captured as `lit.view`'s
                         (looks_lut.bin: file, n, lo, hi, zero, floor)
              lit        the lit scene (version 5; mkmmd/blender/build/bake_lit.py has the records): the view transform,
                         film and EEVEE settings, world, lights, material node graphs, images, cameras' depth of field and
                         every mesh the clip shows as Blender renders it, checked against Blender's own evaluation
  bake.bin    float32: the clip on each of its frames (in a freeze the world on the frame it holds and the cameras on
              their own keys, as mk render draws it), in glTF's axes (+Y up: Blender's (x, y, z) is glTF's (x, z, -y)):
              joints   per armature, frame and bone, the 3x4 matrix (12 floats, column by column) that takes a point of
                       the armature's rest pose, where it is in the world on that frame, to where the bone carries it
              nodes    per mesh, the 3x4 matrix that places its glTF vertices on each frame (one when it never moves):
                       its world matrix when the exporter wrote them in the mesh's own space ("vertices": "local"),
                       its motion since the export frame (frame0) when it wrote them where they were in the world
                       then ("world": skinned meshes)
              shown    per mesh whose visibility changes, 1 or 0 on each frame
              morphs   per mesh with shape keys, their values on each frame (glTF's morph target order)
              cameras  per shot camera, on each frame its 3x4 world matrix, lens (mm), shift x and shift y (fractions of
                       the larger side of the picture); its sensor, fit and clip range are in bake.json
              by_frame per geometry its vertices in the world (position x y z, normal x y z) and its triangles (three
                       vertex indices and a material slot each)
              rings    per point ring, x y z on each frame
              looks    per tint pair, its value on each frame
              lit      the lit section's per-frame values (lights, depth of field, animated node values, the meshes'
                       matrices, visibility and shape-key values)
  lit.bin     the lit meshes' vertex attributes, triangles and shape-key deltas, little-endian (bake_lit.py)
  view_lut.bin  Blender's display transform for the scene's view settings, captured (bake_lit.py)
  view_lut_<i>.bin  the same for each other look a [[look.span]] shows its frames through (bake_lit.py: `view` spans)
  looks_lut.bin  the Standard view the looks' passes go through, captured the same way
  images/     the packed and generated images the lit materials use, as files

A vertex v of a mesh (its glTF positions, morph targets added) is at N v on a frame, N the mesh's node matrix; a skinned
one at sum_i w_i J_i N v, J_i its joints' matrices on that frame."""
import contextlib
import json
import os
import shutil
import struct
import subprocess
import time

import bpy
import numpy as np

from ...core import fisheye as FE
from ...core import rings as RG
from ...core import transition as TR
from .. import fisheye as FEB
from .. import freeze as FRZ
from .. import scope as SCOPE
from .. import looks_build as LB
from . import BuildError
from . import bake_lit as BL
from . import partial as PT

AXES = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
FLEX_TYPES = ("CURVE", "SURFACE", "FONT", "META")           # evaluated into a mesh on every frame
FLEX_CAP = 50_000_000                                        # floats one object may add to bake.bin (200 MB): a worn
#                                                              strap's band is 63 000 a pose, 12 poses a second
IMAGE_NODES = ("TEX_IMAGE", "TEX_ENVIRONMENT")


def gl(m):
    """Blender matrices (..., 4, 4) in glTF's axes."""
    return AXES @ np.asarray(m, float) @ AXES.T


def affine(m):
    """(..., 4, 4) -> (..., 12): the top three rows, column by column (what a shader's mat4 needs, less its last row)."""
    m = np.asarray(m, float)
    return np.swapaxes(m[..., :3, :], -1, -2).reshape(*m.shape[:-2], 12)


def pose_matrices(arm, buf):
    """The armature's pose bones' matrices (armature space), (n, 4, 4). foreach_get gives each one column by column."""
    arm.pose.bones.foreach_get("matrix", buf)
    return buf.reshape(-1, 4, 4).transpose(0, 2, 1)


def plain_materials(objs):
    """Give every MMD material of `objs` (mmd_tools' shader group) a Principled BSDF the glTF exporter reads: its base
    texture (`mmd_base_tex`) as base colour, and as alpha when the material blends; without one, its diffuse colour."""
    seen = set()
    for o in objs:
        for slot in o.material_slots:
            m = slot.material
            if m is None or m.name in seen or m.node_tree is None:
                continue
            seen.add(m.name)
            nt = m.node_tree
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
            if out is None or not out.inputs["Surface"].links or out.inputs["Surface"].links[0].from_node.type != "GROUP":
                continue
            group = out.inputs["Surface"].links[0].from_node
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            tex = nt.nodes.get("mmd_base_tex")
            if tex is not None and getattr(tex, "image", None) is not None:
                nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
                if m.blend_method != "OPAQUE":
                    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            else:
                col = group.inputs.get("Diffuse Color")
                rgb = col.default_value[:3] if col is not None and hasattr(col, "default_value") else m.diffuse_color[:3]
                bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


@contextlib.contextmanager
def quick_links():
    """While it is open a node socket's `links` come from a table made once per node tree, the same links in the same
    order. Blender's own property walks every link of the tree on each read, and the glTF exporter reads it at every
    step of its search behind each material socket: a scene with a hundred procedural materials spent 93 of its 109
    export seconds there. The trees must not change while it is open."""
    cls = bpy.types.NodeSocket
    own = cls.__dict__["links"]
    tables = {}

    def links(sock):
        tree = sock.id_data
        table = tables.get(tree.as_pointer())
        if table is None:
            table = tables[tree.as_pointer()] = {}
            for link in tree.links:
                for end in {link.from_socket.as_pointer(), link.to_socket.as_pointer()}:
                    table.setdefault(end, []).append(link)
        found = table.get(sock.as_pointer(), [])
        if not sock.is_output:
            found = sorted(found, key=lambda link: link.multi_input_sort_id, reverse=True)
        return tuple(found)
    cls.links = property(links, doc=own.__doc__)
    try:
        yield
    finally:
        cls.links = own


def _cut(sc, ctx, outputs):
    """Per output, the cut: [{shot, from, to (clip seconds), camera}] from the shots stage's table."""
    shots = sorted((e for e in _table(sc) if not e.get("plate")), key=lambda e: e["from"])
    return {o["name"]: [{"shot": e["name"], "from": round(ctx.time(e["from"]), 4), "to": round(ctx.time(e["to"]), 4),
                         "camera": e["cameras"].get(o["name"])} for e in shots if e["cameras"].get(o["name"])]
            for o in outputs}


def _table(sc):
    try:
        return json.loads(sc.get("mk_shots", "[]"))
    except ValueError:
        return []


# ================================================================================================= what a look draws
def _texture_node(nt, seen):
    """Blender's active texture of a node tree as Workbench finds it: the active node when it is a texture, else the
    first texture node, else one in a group (Python cannot see the active-texture flag of an inactive node)."""
    act = nt.nodes.active
    if act is not None and act.type.startswith("TEX_") and act.type != "TEX_COORD":
        return act
    for node in nt.nodes:
        if node.type.startswith("TEX_") and node.type != "TEX_COORD":
            return node
    for node in nt.nodes:
        if node.type == "GROUP" and node.node_tree is not None and node.node_tree.name not in seen:
            seen.add(node.node_tree.name)
            found = _texture_node(node.node_tree, seen)
            if found is not None:
                return found
    return None


def _workbench_texture(m):
    """The image texture node Workbench's Texture colour draws `m` with, or None (it draws the viewport colour)."""
    if not m.use_nodes or m.node_tree is None:
        return None
    node = _texture_node(m.node_tree, set())
    return node if node is not None and node.type in IMAGE_NODES and getattr(node, "image", None) is not None else None


def _glb_image(m):
    """The image the glTF exporter takes as `m`'s base texture: the one on the Principled BSDF's Base Color that the
    active output shows (after plain_materials), or None."""
    if not m.use_nodes or m.node_tree is None:
        return None
    out = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    links = out.inputs["Surface"].links if out is not None else ()
    bsdf = links[0].from_node if links else None
    if bsdf is None or bsdf.type != "BSDF_PRINCIPLED" or not bsdf.inputs["Base Color"].links:
        return None
    src = bsdf.inputs["Base Color"].links[0].from_node
    return src.image if src.type == "TEX_IMAGE" else None


def _material(m, node):
    """bake.json's record of a material (`node`: its Workbench texture node, found before plain_materials ran)."""
    out = {"alpha": round(float(m.diffuse_color[3]), 6), "color": [round(float(c), 6) for c in m.diffuse_color[:3]],
           "texture": "none"}
    if node is not None:
        img = node.image
        out.update(texture="glb" if _glb_image(m) == img else "other", image=img.name,
                   cutoff=img.alpha_mode not in ("NONE", "CHANNEL_PACKED"), premul=img.alpha_mode == "PREMUL",
                   srgb=img.colorspace_settings.name == "sRGB", closest=getattr(node, "interpolation", "Linear") == "Closest",
                   extension=getattr(node, "extension", "REPEAT"))
    return out


def _baked(o):
    """How the bake holds an object a look sorts: ("glb" | "by_frame" | None, why)."""
    if LB.is_type(o):
        return None, "type (the text stage's): drawn by Blender"
    if o.type == "MESH":
        for ps in o.particle_systems:
            if ps.settings.render_type in ("OBJECT", "COLLECTION", "PATH"):
                return None, f"particle system {ps.name!r}"
        if any(md.show_render and md.type not in ("ARMATURE", "PARTICLE_SYSTEM") for md in o.modifiers):
            return "by_frame", None
        return "glb", None
    if o.type in FLEX_TYPES:
        return "by_frame", None
    return None, f"a {o.type.lower()} object"


def _blocks(sc):
    """Objects no look sorts or hides that Workbench draws, and the bake cannot hold: (object, why)."""
    out = []
    for o in sc.objects:
        if not LB.renders(o):
            continue
        if o.type == "EMPTY" and o.instance_type == "COLLECTION" and o.instance_collection is not None:
            out.append((o, f"instances collection {o.instance_collection.name!r}"))
        elif o.instance_type in ("VERTS", "FACES") and o.children:
            out.append((o, "instances its children"))
        elif o.type in ("VOLUME", "GPENCIL", "GREASEPENCIL"):
            out.append((o, f"a {o.type.lower()} object"))
    return out


def _ranges(flags):
    """[[k0, k1), ...] where `flags` is true."""
    out, start = [], None
    for k, v in enumerate(flags):
        if v and start is None:
            start = k
        elif not v and start is not None:
            out.append([start, k])
            start = None
    if start is not None:
        out.append([start, len(flags)])
    return out


def _workbench(sc):
    sh = sc.display.shading
    sl = bpy.context.preferences.studio_lights.get(sh.studio_light)
    lights = [{"use": bool(L.use), "direction": [round(float(v), 6) for v in L.direction],
               "diffuse": [round(float(v), 6) for v in L.diffuse_color], "wrap": round(float(L.smooth), 6)}
              for L in (sl.solid_lights if sl is not None else [])]
    return {"studio": sh.studio_light, "lights": lights,
            "ambient": [round(float(v), 6) for v in sl.light_ambient] if sl is not None else [1.0, 1.0, 1.0],
            "rotate_z": round(float(sh.studiolight_rotate_z), 6), "cull": bool(sh.show_backface_culling)}


def tint_holders(sc):
    """The (object, custom property) pairs the silhouette looks' background layers follow (styles.Looks._update_silhouette):
    every `tint` layer of the shots' looks and of the [[medium]] windows' looks, each pair once, in the order met."""
    looks = [lk for e in _table(sc) for lk in (e.get("styles") or {}).values()]
    try:
        media = json.loads(sc.get("mk_medium") or "[]")
    except ValueError:
        media = []
    looks += [lk for w in media for lk in (w.get("styles") or {}).values()]
    out = []
    for lk in looks:
        for layer in ((lk or {}).get("silhouette") or {}).get("tint") or []:
            pair = (layer["object"], layer["prop"])
            if pair not in out:
                out.append(pair)
    return out


def tint_value(holder, prop):
    """A tint holder's property on the frame the scene stands on, as the silhouette reads it: 0 for a missing object or
    property."""
    ob = bpy.data.objects.get(holder)
    return float(ob[prop]) if ob is not None and prop in ob.keys() else 0.0


def standard_view(sc, part):
    """The Standard view (no look, exposure 0, gamma 1, no curve) the looks' passes are saved through
    (styles.Looks._film), captured into part/looks_lut.bin as bake_lit captures the scene's own view: its record
    {file, n, lo, hi, zero, floor}."""
    vs = sc.view_settings
    keys = ("look", "view_transform", "exposure", "gamma", "use_curve_mapping")
    saved = [(k, getattr(vs, k)) for k in keys]
    try:
        for k, v in zip(keys, ("None", "Standard", 0.0, 1.0, False)):
            setattr(vs, k, v)
        lut, zero, floor = BL._capture(sc, part)
    finally:
        for k, v in reversed(saved):                       # the look last: setting the transform resets it
            setattr(vs, k, v)
    lut.astype("<f4").tofile(os.path.join(part, "looks_lut.bin"))
    return {"file": "looks_lut.bin", "n": BL.LUT_N, "lo": BL.LUT_LO, "hi": BL.LUT_HI, "zero": zero.tolist(),
            "floor": floor.tolist()}


class Flex:
    """An object baked frame by frame: its evaluated mesh in the world on each frame it shows (see the docstring)."""

    def __init__(self, ob, n):
        self.ob = ob
        self.frames = [-1] * n
        self.geoms = []            # [vertex array index, count, triangle array index, count]
        self.verts, self.tris = [], []
        self.size = 0
        self.why = None

    def add(self, k, dg, meshes):
        """Frame k's geometry, from the evaluated mesh `meshes` (bake_lit.Meshes) makes once a frame."""
        if self.why is not None or self.ob.hide_render:
            return
        ev = self.ob.evaluated_get(dg)
        vn, tri = _mesh_arrays(ev, meshes.get(ev))
        if self.geoms and np.array_equal(vn, self.verts[self.geoms[-1][0]]):
            if np.array_equal(tri, self.tris[self.geoms[-1][2]]):
                self.frames[k] = len(self.geoms) - 1
                return
        ti = len(self.tris) - 1 if self.tris and np.array_equal(tri, self.tris[-1]) else None
        if ti is None:
            self.tris.append(tri)
            ti = len(self.tris) - 1
            self.size += tri.size
        self.verts.append(vn)
        self.size += vn.size
        self.geoms.append([len(self.verts) - 1, len(vn), ti, len(tri)])
        self.frames[k] = len(self.geoms) - 1
        if self.size > FLEX_CAP:
            self.why = f"too big to bake on every frame (over {FLEX_CAP * 4 // 1000000} MB)"
            self.verts, self.tris, self.geoms = [], [], []


def _mesh_arrays(ob, me):
    """An evaluated mesh in the world, glTF's axes: ((n, 6) float32 position and normal per vertex, (m, 4) float32
    triangles: three vertex indices and a material slot). Faces drawn flat or with split normals get vertices of their
    own (Blender's normals domain)."""
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    tv = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    mat = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get("material_index", mat)
    domain = me.normals_domain
    if domain == "POINT":
        nor = np.empty(nv * 3, np.float32)
        me.vertex_normals.foreach_get("vector", nor)
        pos, nor, tris = co, nor.reshape(-1, 3), tv.reshape(-1, 3)
    else:
        pos = co[tv]
        if domain == "FACE":
            fn = np.empty(len(me.polygons) * 3, np.float32)
            me.polygon_normals.foreach_get("vector", fn)
            pi = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("polygon_index", pi)
            nor = np.repeat(fn.reshape(-1, 3)[pi], 3, axis=0)
        else:
            cn = np.empty(len(me.loops) * 3, np.float32)
            me.corner_normals.foreach_get("vector", cn)
            tl = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", tl)
            nor = cn.reshape(-1, 3)[tl]
        tris = np.arange(nt * 3, dtype=np.int32).reshape(-1, 3)
    M = np.array(ob.matrix_world)
    if abs(np.linalg.det(M[:3, :3])) < 1e-12:      # scaled to nothing (a prop popped out by its scale keys): it shows nothing
        return np.zeros((0, 6), np.float32), np.zeros((0, 4), np.float32)
    p = (pos @ M[:3, :3].T + M[:3, 3]) @ AXES[:3, :3].T
    n = nor @ np.linalg.inv(M[:3, :3]) @ AXES[:3, :3].T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    vn = np.concatenate([p, n], 1).astype(np.float32)
    return vn, np.concatenate([tris, mat[:, None]], 1).astype(np.float32)


# ================================================================================================= the bake
def bake(ctx, out_dir):
    sc = bpy.context.scene
    t0 = time.time()
    prints = PT.fingerprints(sc)                   # for the frames record, and a partial bake's live objects
    t_prints = time.time() - t0
    n = int(round(ctx.duration * ctx.fps))
    frames = [ctx.frame0 + k for k in range(n)]
    wins = FRZ.windows(sc)
    outputs = [{"name": o["name"], "size": list(o["size"])} for o in ctx.data.get("output", [])] or \
              [{"name": "main", "size": [sc.render.resolution_x, sc.render.resolution_y]}]
    cut = _cut(sc, ctx, outputs)
    cams = sorted({c for e in _table(sc) for c in (e.get("cameras") or {}).values() if c in bpy.data.objects})
    looks = LB.look_objects(sc)
    how = {o.name: _baked(o) for o in looks}
    blocks = _blocks(sc)
    flex = [Flex(o, n) for o in looks if how[o.name][0] == "by_frame"]
    meshes = [o for o in sc.objects if o.type == "MESH" and not LB.is_type(o) and
              (o.name not in how or how[o.name][0] == "glb")]
    arms = {}
    for o in meshes:
        a = o.find_armature()
        if a is not None:
            arms[a.name] = a
    arms = [arms[k] for k in sorted(arms)]
    keyed = [o for o in meshes if o.data.shape_keys is not None and len(o.data.shape_keys.key_blocks) > 1]
    ring_tab = json.loads(sc.get("mk_rings") or "{}")
    rings = ring_tab.get("rings") or []
    point_rings = [r for r in rings if r["center"]["mode"] != "frame"]

    joints = {a.name: np.empty((n, len(a.pose.bones), 12), np.float32) for a in arms}
    bufs = {a.name: np.empty(16 * len(a.pose.bones), np.float32) for a in arms}
    rest = {a.name: np.linalg.inv(np.array([np.array(b.matrix_local) for b in a.data.bones])) for a in arms}
    order_ok = {a.name: [b.name for b in a.data.bones] == [p.name for p in a.pose.bones] for a in arms}
    if not all(order_ok.values()):
        raise BuildError(f"bake: an armature's pose bones are not in its bones' order ({[k for k, v in order_ok.items() if not v]})")
    node_arr, shown_arr = np.empty((len(meshes), n, 4, 4)), np.empty((len(meshes), n), bool)
    nodes = {o.name: node_arr[i] for i, o in enumerate(meshes)}
    shown = {o.name: shown_arr[i] for i, o in enumerate(meshes)}
    morphs = {o.name: np.empty((n, len(o.data.shape_keys.key_blocks) - 1), np.float32) for o in keyed}
    kbuf = {o.name: np.empty(len(o.data.shape_keys.key_blocks), np.float32) for o in keyed}
    cam_data = {c: np.empty((n, 15), np.float32) for c in cams}
    cam_clip = {c: np.empty((n, 2), np.float32) for c in cams}             # its clip range: keyed by the clip stage
    vis_names = [o.name for o in looks + [b for b, _ in blocks]]
    vis_arr = np.zeros((len(vis_names), n), bool)
    vis = {name: vis_arr[i] for i, name in enumerate(vis_names)}
    centres = {r["index"]: np.full((n, 3), np.nan, np.float32) for r in point_rings}
    ring_errors = {}
    tints = tint_holders(sc)
    tint_vals = np.zeros((len(tints), n), np.float32)
    clip = ctx.clip                                # the clip stage's work, left to this loop (clip.py)
    if clip is not None and (not frames or loop_changes(sc)):   # the loop may see the scene otherwise: the stage's own
        clip.run(sc)                                             # pass first, on the scene as built, and saved with it
        _clipped(ctx, clip)
        clip = None
    part = out_dir + ".part"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    lit = BL.Lit(sc, n, cams, part, ctx.log, ctx=ctx, outputs=outputs, last=out_dir)
    st = {"n": n, "meshes": meshes, "node_arr": node_arr, "shown_arr": shown_arr, "vis_names": vis_names,
          "vis_arr": vis_arr, "morphs": morphs, "tints": tints, "tint_vals": tint_vals, "lit": lit, "flex": flex,
          "joints": joints, "bone_names": {a.name: [b.name for b in a.pose.bones] for a in arms},
          "point_rings": point_rings, "cams": cams, "clip": clip}
    plan = PT.plan(ctx, sc, out_dir, prints, lit, clip, st)   # one cast member's change: only what it reaches
    live = kept = None
    arms_live, keyed_live, flex_live, tints_live = arms, keyed, flex, list(enumerate(tints))
    if plan is not None:
        live, kept, lit.live = plan.live, plan.kept, plan.live
        arms_live, keyed_live = [a for a in arms if a.name in live], [o for o in keyed if o.name in live]
        flex_live = [fx for fx in flex if fx.ob.name in live]
        tints_live = [(i, ht) for i, ht in enumerate(tints) if ht[0] in live]
    elif clip is not None:                         # its frames before the clip's, in their order
        clip.run(sc, [f for f in clip.live if f < frames[0]])
    loop = dict.fromkeys(("frame_set", "transforms", "by_frame", "lit", "rings_tints", "clip"), 0.0)   # s, all frames
    t_setup = time.time() - t0
    order = {o.name: i for i, o in enumerate(bpy.data.objects)}     # every object's matrix and visibility in one read
    mesh_at = np.array([order[o.name] for o in meshes], int)
    vis_at = np.array([order[name] for name in vis_names], int)
    all_m, all_h = np.empty(16 * len(bpy.data.objects), np.float32), np.empty(len(bpy.data.objects), bool)
    stack = contextlib.ExitStack()
    t_rest = 0.0
    try:
        if plan is not None:
            stack.enter_context(SCOPE.only(plan.scope))
            for f in sorted(f for f in (clip.live if clip is not None else ()) if f < frames[0]):
                FRZ.frame_set(sc, f, wins)
                clip.frame(f, kept, live)
        for k, f in enumerate(frames):
            ta = time.perf_counter()
            FRZ.frame_set(sc, f, wins)
            tb = time.perf_counter()
            for a in arms_live:
                W = np.array(a.matrix_world)
                T = W @ pose_matrices(a, bufs[a.name]) @ rest[a.name] @ np.linalg.inv(W)
                joints[a.name][k] = affine(gl(T))
            bpy.data.objects.foreach_get("matrix_world", all_m)
            bpy.data.objects.foreach_get("hide_render", all_h)
            node_arr[:, k] = all_m.reshape(-1, 4, 4)[mesh_at].transpose(0, 2, 1)
            shown_arr[:, k] = ~all_h[mesh_at]
            vis_arr[:, k] = ~all_h[vis_at]
            for o in keyed_live:
                o.data.shape_keys.key_blocks.foreach_get("value", kbuf[o.name])
                morphs[o.name][k] = kbuf[o.name][1:]
            for c in cams:
                ob = bpy.data.objects[c]
                cam_data[c][k, :12] = affine(gl(np.array(ob.matrix_world)))
                cam_data[c][k, 12:] = (ob.data.lens, ob.data.shift_x, ob.data.shift_y)
                cam_clip[c][k] = (ob.data.clip_start, ob.data.clip_end)
            dg = bpy.context.evaluated_depsgraph_get()
            evaluated = BL.Meshes()                # each by-frame object's evaluated mesh, made once for both passes
            tc = time.perf_counter()
            try:
                for fx in flex_live:
                    fx.add(k, dg, evaluated)
                td = time.perf_counter()
                lit.sample(k, dg, evaluated)
            finally:
                evaluated.clear()
            te = time.perf_counter()
            if point_rings:
                live = {r["index"] for r in RG.live(rings, (f - ring_tab["frame0"]) / ring_tab["fps"])}
                for r in point_rings:
                    if r["index"] in live and r["index"] not in ring_errors:
                        try:
                            centres[r["index"]][k] = AXES[:3, :3] @ np.array(LB.ring_point(r, f))
                        except RuntimeError as e:
                            ring_errors[r["index"]] = str(e)
            for i, (holder, prop) in tints_live:
                tint_vals[i, k] = tint_value(holder, prop)
            tf = time.perf_counter()
            loop["frame_set"] += tb - ta
            loop["transforms"] += tc - tb
            loop["by_frame"] += td - tc
            loop["lit"] += te - td
            loop["rings_tints"] += tf - te
            if clip is not None:                   # the clip stage's depth search on the frame the bake stands on
                clip.frame(f, kept, live)
                loop["clip"] += time.perf_counter() - tf
        if plan is not None:
            for f in sorted(f for f in (clip.live if clip is not None else ()) if f > frames[-1]):
                FRZ.frame_set(sc, f, wins)
                clip.frame(f, kept, live)
            stack.close()                          # the whole scene again: the self-check's frames, the clip's redone
            tr = time.time()
            plan.why["truth_frames"], plan.why["clip_redone"] = plan.walk_rest(sc, wins, lit, clip)
            t_rest = time.time() - tr
    finally:
        stack.close()
        FRZ.release()
        lit.restore()                              # the render settings and screen type it changed for the loop
    if plan is not None:
        plan.fill(st)
    if clip is not None:                           # its frames after the clip's; keyed, the .blend saved with them
        if plan is None:
            clip.run(sc, [f for f in clip.live if f > frames[-1]])
        _clipped(ctx, clip)
        keyed = {bpy.data.objects[c].data.name for c in clip.got}
        for c in cams:                             # what each camera's clip_start is on the frames, keyed now
            cd = bpy.data.objects[c].data
            if cd.name in keyed:
                fc = cd.animation_data.action.fcurves.find("clip_start")
                cam_clip[c][:, 0] = [fc.evaluate(f) for f in frames]

    keep = [o for o in meshes if shown[o.name].any()]
    if not keep and not any(fx.geoms for fx in flex) and not lit.shows_any():   # a scene built only so far (`--until
        shutil.rmtree(out_dir, ignore_errors=True)                               # scene`): nothing to look at
        shutil.rmtree(part, ignore_errors=True)
        ctx.log("bake: no mesh shows on any frame of the clip, nothing baked")
        return {"out": None, "skipped": "no mesh shows on any frame of the clip"}
    used_arms = sorted({o.find_armature().name for o in keep if o.find_armature() is not None} |
                       {a for a in lit.armatures() if a in joints})
    mat_names = []
    for o in looks:
        for m in LB.look_materials(o):
            if m not in mat_names:
                mat_names.append(m)
    wb_nodes = {m: _workbench_texture(bpy.data.materials[m]) for m in mat_names}   # before plain_materials relinks

    sc.frame_set(ctx.frame0)                       # the export frame: each node's matrix on it is nodes[...][0]
    st["node_objects"] = dict(lit.node_objects)    # all the loop read: capture keeps those the materials use
    lit.capture()                                  # the node graphs as they are, before plain_materials relinks them
    t_glb = time.time()
    glb = os.path.join(part, "scene.glb")
    export_glb(keep, [bpy.data.objects[a] for a in used_arms], glb, ctx.log)
    spaces = vertex_spaces(glb, keep, nodes) if keep else {}
    t_glb = time.time() - t_glb

    blob, size = [], 0
    rows = []                                      # what is written a row a frame: [float offset, floats a row] or
    #                                                [..., scope]: the rows of one thing only some frames show
    index = {"armatures": [], "nodes": [], "shown": [], "morphs": [], "cameras": [], "by_frame": []}

    def put(arr, per_frame=False, scope=None):
        """Add float32 values to bake.bin; the float offset they start at. `per_frame`: `arr` has one row for each of
        the clip's frames, which bake.json's `per_frame` then lists: a render compares a frame's rows with the last
        bake's to keep the frames a rebuild did not change (mkmmd.render.reuse). `scope`: whose rows they are, when
        only the frames that show it read them: "camera:NAME" (where it is, its lens, its clip range, its focus: the
        frames seen through it), "armature:NAME" (its joints: the frames that show a mesh it bends), "mesh:NAME" (a
        mesh's own matrix, shape keys and attributes: the frames that show it). Anything not marked counts as part of
        every frame, so a mark is only ever a claim that row k is frame k's, and a scope that only its own frames
        read it."""
        nonlocal size
        a = np.ascontiguousarray(arr, np.float32).ravel()
        if per_frame and a.size:
            if len(arr) != n:
                raise BuildError(f"bake: an array of {len(arr)} rows marked as one row a frame of {n}")
            rows.append([size, a.size // n] + ([scope] if scope else []))
        blob.append(a)
        size += a.size
        return size - a.size

    for a in arms:
        if a.name in used_arms:
            index["armatures"].append({"name": a.name, "bones": [b.name for b in a.pose.bones],
                                       "offset": put(joints[a.name], per_frame=True, scope=f"armature:{a.name}")})
    for o in keep:
        if o.name not in spaces:
            continue
        N = gl(nodes[o.name])
        if spaces[o.name] == "world":              # its vertices are where they were on the export frame: move them on
            N = N @ np.linalg.inv(N[0])
        m = affine(N)
        still = np.allclose(m, m[:1], atol=1e-7)
        index["nodes"].append({"name": o.name, "vertices": spaces[o.name], "frames": 1 if still else n,
                               "offset": put(m[:1] if still else m, per_frame=not still, scope=f"mesh:{o.name}"),
                               "armature": o.find_armature().name if o.find_armature() is not None else None})
        if not shown[o.name].all():
            index["shown"].append({"name": o.name, "offset": put(shown[o.name].astype(np.float32), per_frame=True)})
        if o.name in morphs:
            index["morphs"].append({"name": o.name, "count": int(morphs[o.name].shape[1]),
                                    "offset": put(morphs[o.name], per_frame=True, scope=f"mesh:{o.name}")})
    for c in cams:
        cd = bpy.data.objects[c].data
        rec = {"name": c, "sensor": float(cd.sensor_width), "sensor_height": float(cd.sensor_height), "fit": cd.sensor_fit,
               "offset": put(cam_data[c], per_frame=True, scope=f"camera:{c}"),
               "clip_at": put(cam_clip[c], per_frame=True, scope=f"camera:{c}")}
        try:
            fish = FE.params(FEB.fields(cd))
        except FE.FisheyeError as e:
            raise BuildError(f"bake: camera {c!r}: {e}") from None
        if fish is not None:
            rec["fisheye"] = {"projection": fish[0], "lens": fish[1], "field": fish[2]}
        index["cameras"].append(rec)
    for fx in flex:
        if fx.why is None and fx.geoms:
            v_at = [put(v) for v in fx.verts]
            t_at = [put(t) for t in fx.tris]
            index["by_frame"].append({"name": fx.ob.name, "materials": [s.material.name if s.material else None
                                                                      for s in fx.ob.material_slots],
                                    "geoms": [[v_at[vi], nv, t_at[ti], nt] for vi, nv, ti, nt in fx.geoms],
                                    "frames": fx.frames})
    baked = {e["name"] for e in index["nodes"]} | {e["name"] for e in index["by_frame"]}
    flex_why = {fx.ob.name: fx.why for fx in flex if fx.why is not None}
    objects = []
    for o in looks:
        kind, why = how[o.name]
        ranges = _ranges(vis[o.name])
        if kind is not None and o.name not in baked:
            kind, why = None, flex_why.get(o.name) or ("never shows in the clip" if not ranges else "not exported")
        rec = LB.record(o)
        objects.append({"name": o.name, "type": o.type, "collections": list(rec.collections), "props": sorted(rec.props),
                        "text": LB.is_type(o), "soft": LB.is_soft(o), "materials": LB.look_materials(o),
                        "shadow": bool(o.display.show_shadows),
                        "baked": kind, **({"why": why} if why else {}), "shows": ranges})
    ring_doc = {"table": ring_tab or None, "points": {}, "errors": {str(i): e for i, e in ring_errors.items()}}
    for i, c in centres.items():
        ring_doc["points"][str(i)] = put(c, per_frame=True)
    look_doc = {"tints": [{"object": holder, "prop": prop, "offset": put(tint_vals[i], per_frame=True)}
                          for i, (holder, prop) in enumerate(tints)], "lut": standard_view(sc, part)}
    lit_doc = lit.finish(put, index["armatures"], looks={o["name"] for o in objects})
    np.concatenate(blob).astype("<f4").tofile(os.path.join(part, "bake.bin"))
    lit_doc["check"] = lit.check(index["armatures"])
    doc = {"version": 5, "fps": ctx.fps, "frame0": ctx.frame0, "frames": n, "duration": ctx.duration, "glb": "scene.glb",
           "outputs": outputs, "cut": cut, "shots": _table(sc), "freezes": wins, **index, "objects": objects,
           "blocks": [{"name": b.name, "why": why, "shows": _ranges(vis[b.name])} for b, why in blocks],
           "materials": {m: _material(bpy.data.materials[m], wb_nodes[m]) for m in mat_names},
           "rings": ring_doc, "workbench": _workbench(sc), "screen": sum(1 for o in sc.objects if "mk_screen" in o.keys()),
           "medium": json.loads(sc.get("mk_medium") or "[]"), "looks": look_doc, "lit": lit_doc, "per_frame": rows}
    with open(os.path.join(part, "bake.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(part, out_dir)
    t_record = PT.save(ctx, out_dir, prints, st, time.time())
    report = {"out": out_dir, "frames": n, "meshes": len(index["nodes"]), "by_frame": len(index["by_frame"]),
              "armatures": len(index["armatures"]), "cameras": len(cams),
              "glb_mb": round(os.path.getsize(os.path.join(out_dir, "scene.glb")) / 1e6, 1),
              "bin_mb": round(size * 4 / 1e6, 1), "export_seconds": round(t_glb, 1), "lit": lit.report(out_dir),
              "setup_seconds": round(t_setup, 1), "loop_seconds": {k: round(v, 1) for k, v in loop.items()},
              "seconds": round(time.time() - t0, 1)}
    if flex_why:
        report["not_by_frame"] = flex_why
    worst = {k: v for k, v in report["lit"]["check_mm"].items() if v > BL.CHECK_MM}
    if worst:
        ctx.log(f"WARNING bake: lit meshes rebuilt from the bake miss Blender's by more than {BL.CHECK_MM} mm: {worst}")
    report["record_seconds"] = {"fingerprints": round(t_prints, 2), "save": t_record}
    if plan is not None:
        report["partial"] = dict(plan.why, rest_seconds=round(t_rest, 1))
    ctx.log("bake", report)
    return report


def export_glb(keep, arms, glb, log):
    """scene.glb: the meshes `keep` with their armatures `arms` (and every parent: the exporter leaves out a child of
    one it skips) as Blender's glTF exporter writes them on the frame the scene stands on (the bake's: frame0, where
    nodes[...][0] is; not frame 0, where a root keyed by a walk or a vehicle stands elsewhere), their MMD materials
    given a Principled BSDF first (`plain_materials`: the materials change; the bake captured them before). An empty
    glb when `keep` is empty."""
    if not keep:
        _empty_glb(glb)
        return
    plain_materials(keep)
    bpy.ops.object.select_all(action="DESELECT")
    chain = {o.name: o for o in list(keep) + list(arms)}
    for o in list(chain.values()):
        p = o.parent
        while p is not None:
            chain.setdefault(p.name, p)
            p = p.parent
    for o in chain.values():
        try:
            o.hide_set(False)
            o.select_set(True)
        except RuntimeError:                       # not in the view layer: the exporter cannot see it either
            log("bake: not in the view layer, left out:", o.name)
    with quick_links():
        bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=False,
                                  export_animations=False, export_skins=True, export_morph=True,
                                  export_morph_normal=False, export_cameras=False, export_lights=False,
                                  export_yup=True, export_current_frame=True)


def _empty_glb(path):
    """A glb with an empty scene (every mesh the clip shows is baked frame by frame)."""
    doc = json.dumps({"asset": {"version": "2.0", "generator": "mk bake"}, "scenes": [{"nodes": []}], "scene": 0,
                      "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": []}).encode("utf-8")
    doc += b" " * (-len(doc) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(doc)) + struct.pack("<II", len(doc), 0x4E4F534A) + doc)


def vertex_spaces(glb, objs, nodes):
    """Where the glTF exporter put each mesh's vertices: "local" (the mesh's own space: its node matrix places it) or
    "world" (where they were in the world on the export frame, as it writes skinned meshes), told by the POSITION bounds
    glTF keeps against the mesh's own bounds and its world bounds on that frame (nodes[name][0]). A mesh it did not
    export is left out; one it put elsewhere is a BuildError."""
    with open(glb, "rb") as fh:
        head = fh.read(20)
        doc = json.loads(fh.read(struct.unpack_from("<I", head, 12)[0]))
    wanted, out = {o.name: o for o in objs}, {}
    for node in doc.get("nodes", []):
        o = wanted.get(node.get("name"))
        if o is None or "mesh" not in node:
            continue
        acc = [doc["accessors"][p["attributes"]["POSITION"]] for p in doc["meshes"][node["mesh"]]["primitives"]]
        lo, hi = np.min([a["min"] for a in acc], 0), np.max([a["max"] for a in acc], 0)
        co = np.empty(3 * len(o.data.vertices))
        o.data.vertices.foreach_get("co", co)
        local = co.reshape(-1, 3) @ AXES[:3, :3].T
        W = gl(nodes[o.name][0])
        world = local @ W[:3, :3].T + W[:3, 3]
        tol = 1e-3 + 1e-4 * float(np.abs(hi - lo).max())
        fits = lambda p: np.allclose(p.min(0), lo, atol=tol) and np.allclose(p.max(0), hi, atol=tol)   # noqa: E731
        if fits(local):
            out[o.name] = "local"
        elif fits(world):
            out[o.name] = "world"
        else:
            raise BuildError(f"bake: the glTF exporter put {o.name}'s vertices neither in its own space nor in the world")
    return out


def loop_changes(sc):
    """Whether the bake's loop may evaluate the scene otherwise than the build left it (bake_lit.Lit evaluates what it
    bakes frame by frame as a render does and shows screen type to the depsgraph in its windows): some object has a
    modifier shown otherwise in renders, a Subdivision Surface or Multires at another render level, a curve or a
    metaball at another render resolution, or it is screen type. Every object is asked, not only those the loop bakes
    frame by frame: a yes may be needless, a no is sure."""
    for o in sc.objects:
        if "mk_screen" in o.keys():
            return True
        for md in o.modifiers:
            if md.show_viewport != md.show_render or (md.type in ("SUBSURF", "MULTIRES") and md.levels != md.render_levels):
                return True
        d = o.data
        if o.type in ("CURVE", "FONT", "SURFACE") and any(getattr(d, "render_" + a, 0) and getattr(d, "render_" + a) !=
                                                          getattr(d, a) for a in ("resolution_u", "resolution_v")):
            return True
        if o.type == "META" and d.render_resolution > 0 and d.render_resolution != d.resolution:
            return True
    return False


def _clipped(ctx, clip):
    """Key the clip stage's work (clip.py: Clip) and save the .blend again with it, on frame0 as the save stage saves
    it; Blender's backup of the .blend stays the one the save stage left (the last build's)."""
    clip.key()
    bpy.context.scene.frame_set(ctx.frame0)
    prefs = bpy.context.preferences.filepaths
    versions = prefs.save_version
    prefs.save_version = 0
    try:
        bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath, compress=True)
    finally:
        prefs.save_version = versions


def run(ctx):
    blend = bpy.data.filepath
    if not blend:
        raise BuildError("bake: the scene is not saved (the bake goes beside the .blend)")
    out = os.path.splitext(blend)[0] + ".bake"
    refused = None
    if ctx.baker == "native":                      # the native assembler on a capture of the scene (bake_native.py)
        from . import bake_native as BN
        try:                                       # a member build bakes whole: the walk's partial saves Blender's
            rep = BN.bake(ctx, out)                # frames, and natively the frames are mkr-rig's
            if ctx.member:                         # what the build reports as its member's (cli build: "member")
                rep["partial"] = {"bake": "whole (native)"}
            return rep
        except BN.Refused as e:
            refused = str(e)
            ctx.log(f"WARNING bake: the native bake refused this scene ({refused}): Blender's walk bakes it")
    try:
        rep = bake(ctx, out)
        if refused is not None:
            rep["native_refused"] = refused
        return rep
    except PT.Refused as e:                        # the readings a partial bake keeps could not all be had
        ctx.log(f"bake: whole after all, not for {ctx.member} alone: {e}")
        ctx.member = None
        if ctx.clip is not None:                   # the clip search made again on the whole scene
            from . import clip as CL
            ctx.clip = CL.Clip(ctx, bpy.context.scene)
            ctx.clip_reach = ctx.clip.reach
        return bake(ctx, out)


def recamera(ctx, out_dir, cams):
    """Write what the bake holds of the shot cameras `cams` (made again on the built scene: build.recamera) as a bake
    of the scene as it now stands writes it: their rows of bake.bin (where each is, its lens, shift and clip range, and
    the lit section's depth of field on every frame, read as the bake's loop reads them) and bake.json's cut and shot
    table; everything else is as it is. The bake is copied (a reflink where the file system makes them), the copy
    written and put in the bake's place."""
    if ctx.baker == "native":                      # the clip search the whole build keys is mkr-rig's (bake_native)
        from . import bake_native as BN
        try:
            return BN.recamera(ctx, out_dir, cams)
        except BN.Refused as e:
            ctx.log(f"WARNING bake: the native bake refused this scene ({e}): Blender's walk's rows")
    t0 = time.time()
    sc = bpy.context.scene
    with open(os.path.join(out_dir, "bake.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    n = int(round(ctx.duration * ctx.fps))
    frames = [ctx.frame0 + k for k in range(n)]
    recs, lit = {r["name"]: r for r in doc["cameras"]}, doc["lit"]["cameras"]
    have = sorted({c for e in _table(sc) for c in (e.get("cameras") or {}).values() if c in bpy.data.objects})
    if doc.get("version") != 5 or doc["frames"] != n or doc["frame0"] != ctx.frame0 or sorted(recs) != have \
            or sorted(lit) != have:
        raise BuildError("bake: the bake beside the scene is not of its cameras (`mk build --bake` bakes it again)")
    obs = [bpy.data.objects[c] for c in cams]
    data = {c: np.empty((n, 15), np.float32) for c in cams}
    clips = {c: np.empty((n, 2), np.float32) for c in cams}
    rows = {c: np.zeros((n, BL.CAMERA_FLOATS), np.float32) for c in cams}
    wins = FRZ.windows(sc)
    with SCOPE.only(obs):                          # the frames of the cameras alone, as the bake's loop reads them
        try:
            for k, f in enumerate(frames):
                FRZ.frame_set(sc, f, wins)
                for c, ob in zip(cams, obs):
                    data[c][k, :12] = affine(gl(np.array(ob.matrix_world)))
                    data[c][k, 12:] = (ob.data.lens, ob.data.shift_x, ob.data.shift_y)
                    clips[c][k] = (ob.data.clip_start, ob.data.clip_end)
                    rows[c][k] = BL.Lit._camera_row(ob)
        finally:
            FRZ.release()
    t_frames = time.time() - t0
    for c, ob in zip(cams, obs):                   # the clip range as keyed (bake: what the clip stage keyed)
        ad = ob.data.animation_data
        fc = ad.action.fcurves.find("clip_start") if ad is not None and ad.action is not None else None
        if fc is not None:
            clips[c][:, 0] = [fc.evaluate(f) for f in frames]
        rec = {"name": c, "sensor": float(ob.data.sensor_width), "sensor_height": float(ob.data.sensor_height),
               "fit": ob.data.sensor_fit, "offset": recs[c]["offset"], "clip_at": recs[c]["clip_at"]}
        fish = FE.params(FEB.fields(ob.data))
        if fish is not None:
            rec["fisheye"] = {"projection": fish[0], "lens": fish[1], "field": fish[2]}
        if rec != recs[c] or lit[c]["type"] != ob.data.type:
            raise BuildError(f"bake: camera {c!r} is not the camera the bake holds (`mk build --bake` bakes it again)")
    part = out_dir + ".part"
    shutil.rmtree(part, ignore_errors=True)
    subprocess.run(["cp", "-a", "--reflink=auto", out_dir, part], check=True)
    with open(os.path.join(part, "bake.bin"), "r+b") as fh:
        for c in cams:
            for arr, at in ((data[c], recs[c]["offset"]), (clips[c], recs[c]["clip_at"]), (rows[c], lit[c]["offset"])):
                fh.seek(4 * at)
                fh.write(np.ascontiguousarray(arr, "<f4").tobytes())
    doc["cut"], doc["shots"] = _cut(sc, ctx, doc["outputs"]), _table(sc)
    points = doc["lit"].get("points") or {}
    if points:                                     # the shot cutting on each point's frame (a cut's time moved)
        plan = ctx.cut_plan()
        asked = BL.point_shots(TR.demands(plan) if TR.has_effects(plan) else {}, ctx.frame0, n)
        if sorted(asked) != sorted(points) or any(asked[k][0] != points[k]["expr"] for k in asked):
            raise BuildError("bake: the layers ask for other points than the bake holds (`mk build --bake`)")
        for key, (_, shots) in asked.items():
            points[key]["frames"] = BL.point_runs(shots)
    with open(os.path.join(part, "bake.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(part, out_dir)
    return {"out": out_dir, "cameras": list(cams), "frames_seconds": round(t_frames, 2),
            "seconds": round(time.time() - t0, 2)}


class Unanswered(LookupError):
    """A look made again on the built scene (build.relook) that changes what only the bake's loop can write."""


def relook(ctx, out_dir):
    """Write what the bake holds of the looks (made again on the built scene: build.relook) as a bake of the scene as it
    now stands writes it: bake.json's shot table and windows (every look normalised), the screen pass's samples per
    look; everything else is as it is. Raises Unanswered, the bake untouched, when the looks reach what the bake's frame
    loop reads (the silhouettes' tint holders: their values on every frame) or the shot table, the cut, the rings or
    the freezes are not what the bake holds. bake.json is written beside and put in its place."""
    t0 = time.time()
    sc = bpy.context.scene
    path = os.path.join(out_dir, "bake.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("version") != 5 or doc["frame0"] != ctx.frame0 or doc["frames"] != int(round(ctx.duration * ctx.fps)):
        raise Unanswered("the bake beside the scene is not of its frames")
    table = _table(sc)
    strip = [{k: v for k, v in e.items() if k != "styles"} for e in table]
    if strip != [{k: v for k, v in e.items() if k != "styles"} for e in doc["shots"]] \
            or _cut(sc, ctx, doc["outputs"]) != doc["cut"]:
        raise Unanswered("the shot table but its looks is not the one the bake holds")
    if [[t["object"], t["prop"]] for t in doc["looks"]["tints"]] != [list(p) for p in tint_holders(sc)]:
        raise Unanswered("a silhouette's tint layers follow other properties than the bake holds (their values on "
                         "every frame)")
    if (json.loads(sc.get("mk_rings") or "{}") or None) != doc["rings"]["table"] or FRZ.windows(sc) != doc["freezes"]:
        raise Unanswered("the rings or the freezes are not the ones the bake holds")
    doc["shots"], doc["medium"] = table, json.loads(sc.get("mk_medium") or "[]")
    screen = doc["lit"].get("screen")
    if screen:
        screen["pass"]["samples"]["looks"] = BL.look_samples(sc)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    os.replace(tmp, path)
    return {"out": out_dir, "seconds": round(time.time() - t0, 2)}
