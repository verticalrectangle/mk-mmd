"""Group 7's extension of Blender's scene backend (mkmmd.scn, `sc.ext("cloth")`): what the sim and cloth stages do
that only Blender does, moved here as it was. Blender's cloth simulation and the garment modelling around it (moving a
garment's faces to objects of their own, binding them to the cloth, hanging trims on its triangles) stay Blender's
(docs/native_build.md: What stays in Blender): Blender only, modelling, becomes a part. The helper meshes the stages
evaluate are made here. Every function takes the scene `sc` first."""
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from .build import BuildError
from .build.cast import material_name


def strap_probe(sc, arm, points, bones, weights):
    """A helper mesh object `mk_strap_points` (Blender's unique name) of loose points `points` (n, 3: the armature's
    rest frame), linked to the scene's own collection, parented to the armature object `arm` and skinned to it (an
    Armature modifier) with `weights` (n, len(bones)): a vertex group per bone in `bones`' order, each holding the
    points of weight > 0 in index order. Evaluated on a frame (`req.mesh`), it is where her skin takes each point.
    The caller removes it (`sc.remove`)."""
    me = bpy.data.meshes.new("mk_strap_points")
    me.from_pydata([tuple(float(c) for c in p) for p in points], [], [])
    ob = bpy.data.objects.new("mk_strap_points", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = arm                                              # it rides the armature object as her meshes do
    for j, b in enumerate(bones):
        vg = ob.vertex_groups.new(name=b)
        for i in np.flatnonzero(weights[:, j] > 0.0):
            vg.add([int(i)], float(weights[i, j]), "REPLACE")
    ob.modifiers.new("armature", "ARMATURE").object = arm
    return ob


def skinned_mesh(sc, name, verts, faces, coll, arm, bones, weights):
    """A mesh object `name` (Blender's unique name) of `verts` (n, 3) and `faces` in `coll`, riding the armature
    object `arm` (its local space the armature's), skinned with `weights` (n, len(bones)): a vertex group per bone
    with any weight > 0, in `bones`' order, holding its vertices of weight > 0 in index order, and an Armature
    modifier `armature`."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], np.asarray(faces).tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.parent = arm
    for j, b in enumerate(bones):
        idx = np.flatnonzero(weights[:, j] > 0.0)
        if len(idx):
            vg = ob.vertex_groups.get(b) or ob.vertex_groups.new(name=b)
            for i in idx:
                vg.add([int(i)], float(weights[i, j]), "REPLACE")
    md = ob.modifiers.new("armature", "ARMATURE")
    md.object = arm
    return ob


def plain_mesh(sc, name, verts, faces, coll):
    """A mesh `name` of `verts` (n, 3) and `faces` (Blender's unique name) as an object of the mesh's name in
    `coll`."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], np.asarray(faces).tolist())
    me.update()
    ob = bpy.data.objects.new(me.name, me)
    coll.objects.link(ob)
    return ob


def open_shape(sc, ob, name, co):
    """A shape key `name` on the mesh object `ob` with its points at `co` (n, 3), after a reference key `Basis` (both
    made as `shape_key_add(from_mix=False)`); returns the key block."""
    ob.shape_key_add(name="Basis", from_mix=False)
    k = ob.shape_key_add(name=name, from_mix=False)
    k.data.foreach_set("co", np.asarray(co, np.float32).ravel())
    return k


def group(sc, ob, name, w):
    """A vertex group `name` on `ob` with the weights `w` (n,), its vertices of weight 0 left out; returns its name."""
    vg = ob.vertex_groups.new(name=name)
    for i in np.flatnonzero(w > 0.0).tolist():
        vg.add([i], float(w[i]), "REPLACE")
    return vg.name


def version(sc):
    """The version of Blender whose cloth simulates (a cached simulation is Blender's of that version)."""
    return bpy.app.version_string


def _coords(ob, dg, buf):
    """(n, 3) the evaluated mesh's vertex coordinates (the object's own space)."""
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.vertices.foreach_get("co", buf)
    ev.to_mesh_clear()
    return buf.reshape(-1, 3).copy()


def simulate(sc, sim, col, coll, goal, collides, settings, frames, start, end, pin):
    """Blender only. Bake Blender's cloth on `sim` (goal weights `goal` in a vertex group `pin`; the vertices where
    `collides` is 0 do not collide) against `col` (Collision, in collection `coll`) over the frames `start`..`end`
    with `settings` (cloth.DEFAULTS' keys); returns (cloth (F, n, 3), its goal (F, n, 3): where the armature alone
    carries it, body (F, m, 3)) on `frames` in the objects' own space, and the seconds the simulation took. The cloth
    modifier is removed after."""
    scene = bpy.context.scene
    vg = sim.vertex_groups.new(name=pin)                  # goal: pinned, else held by the copy's holds or `hold`
    for i, g in enumerate(goal):
        vg.add([i], float(g), "REPLACE")
    col.modifiers.new("collision", "COLLISION")
    col.collision.thickness_outer = 0.001
    col.collision.cloth_friction = 1.0                      # skin is smooth: a bunched sleeve slides back down
    col.collision.use_culling = col.collision.use_normal = True   # cloth found inside goes back out along the normal
    md = sim.modifiers.new("cloth", "CLOTH")
    s, c = md.settings, md.collision_settings
    s.quality = int(settings["quality"])
    s.mass = float(settings["mass"])
    s.tension_stiffness = s.compression_stiffness = float(settings["tension"])
    s.shear_stiffness = float(settings["shear"])
    s.bending_stiffness = float(settings["bending"])
    s.air_damping = float(settings["air"])
    s.vertex_group_mass = pin
    s.pin_stiffness = float(settings["grip"])
    s.use_dynamic_mesh = True                                # its rest shape is the armature's on every frame
    c.use_collision, c.use_self_collision = True, False
    c.distance_min = float(settings["distance"])
    c.collection = coll
    if not collides.all():                                   # Blender's group names the faces that do not collide
        free = sim.vertex_groups.new(name="mk_no_collide")
        free.add([int(i) for i in np.flatnonzero(collides == 0)], 1.0, "REPLACE")
        c.vertex_group_object_collisions = free.name
    pc = md.point_cache
    pc.frame_start, pc.frame_end = start, end
    t0 = time.time()
    with bpy.context.temp_override(scene=scene, object=sim, active_object=sim, point_cache=pc):
        bpy.ops.ptcache.bake(bake=True)
    if not pc.is_baked:
        raise BuildError(f"cloth: Blender did not bake {sim.name}")
    seconds = time.time() - t0
    X = np.zeros((len(frames), len(sim.data.vertices), 3), np.float32)
    G = np.zeros_like(X)
    C = np.zeros((len(frames), len(col.data.vertices), 3), np.float32)
    bx, bc = np.zeros(X.shape[1] * 3, np.float32), np.zeros(C.shape[1] * 3, np.float32)
    for i, f in enumerate(frames):
        scene.frame_set(int(f))
        dg = bpy.context.evaluated_depsgraph_get()
        X[i], C[i] = _coords(sim, dg, bx), _coords(col, dg, bc)
    md.show_viewport = False                                 # the goal: where the armature alone carries it
    for i, f in enumerate(frames):
        scene.frame_set(int(f))
        G[i] = _coords(sim, bpy.context.evaluated_depsgraph_get(), bx)
    sim.modifiers.remove(md)
    return X, G, C, seconds


def separate(sc, m, materials, name, near=None):
    """Blender only: modelling. The faces of `materials` (PMX names) in the member `m`'s meshes moved to meshes of
    their own (named <root>_<name>), keeping their modifiers, weights and shape keys; with `near` = (KDTree of points
    in the armature's space, gap) only their loose pieces that come within `gap` metres of a point (a face centre that
    near), each whole: a brooch standing off the lapel goes all of it or none. Returns the new objects."""
    out = []
    inv = m.arm.matrix_world.inverted()
    for ob in m.meshes:
        slots = {i for i, s in enumerate(ob.material_slots) if s.material and material_name(s.material) in materials}
        if not slots or not any(p.material_index in slots for p in ob.data.polygons):
            continue
        to_arm = inv @ ob.matrix_world
        before = set(bpy.data.objects)
        vl = bpy.context.view_layer
        hidden = (ob.hide_get(), ob.hide_viewport, ob.hide_select)
        ob.hide_set(False)
        ob.hide_viewport = ob.hide_select = False
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        ob.select_set(True)
        vl.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        if ob.mode != "EDIT":
            raise BuildError(f"cloth: could not edit {ob.name} to move its faces of {sorted(materials)} out")
        bm = bmesh.from_edit_mesh(ob.data)
        for seq in (bm.verts, bm.edges, bm.faces):
            for e in seq:
                e.select = False
        faces = [f for f in bm.faces if f.material_index in slots]
        if near is not None:                                        # the loose pieces of those faces, each whole
            piece, close = {}, {}
            for f0 in faces:
                if f0.index in piece:
                    continue
                piece[f0.index], stack = f0.index, [f0]
                while stack:
                    for v in stack.pop().verts:
                        for g in v.link_faces:
                            if g.material_index in slots and g.index not in piece:
                                piece[g.index] = f0.index
                                stack.append(g)
            for f in faces:
                d = near[0].find(to_arm @ f.calc_center_median())[2]
                close[piece[f.index]] = min(close.get(piece[f.index], np.inf), d)
            faces = [f for f in faces if close[piece[f.index]] <= near[1]]
        for f in faces:
            f.select_set(True)
        picked = len(faces)
        bmesh.update_edit_mesh(ob.data)
        if picked:
            bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(False)
        ob.hide_set(hidden[0])
        ob.hide_viewport, ob.hide_select = hidden[1], hidden[2]
        for o in bpy.data.objects:
            if o not in before:
                o.name = f"{m.root.name}_{name}"
                out.append(o)
    return out


def ride(sc, trims, sim, rest, faces, frame):
    """Blender only: modelling. Each loose piece of the `trims` objects as an object of its own, parented to the three
    vertices of the cloth triangle (of `sim`, rest positions `rest` and `faces`) nearest its centre on `frame` (where
    the scene is left): it moves and turns with that triangle, never stretched. Returns the pieces."""
    pieces = []
    vl = bpy.context.view_layer
    for ob in trims:
        before = set(bpy.data.objects)
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        ob.select_set(True)
        vl.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(False)
        pieces += [ob] + [o for o in bpy.data.objects if o not in before]
    centres = np.asarray(rest, float)[np.asarray(faces)].mean(1)
    inv = sim.parent.matrix_world.inverted() if sim.parent else Matrix.Identity(4)
    bpy.context.scene.frame_set(int(frame))
    tri = []
    for ob in pieces:                                               # the triangle nearest each piece's centre
        co = np.zeros(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        M = np.asarray(inv @ ob.matrix_world, float)
        c = (co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]).mean(0)
        tri.append(np.asarray(faces)[int(np.argmin(np.linalg.norm(centres - c, axis=1)))])
    for k, ob in enumerate(pieces):
        ob.name = f"{sim.name[:-len('_cloth')]}_trims{k}"
        keep_world = ob.matrix_world.copy()
        for md in list(ob.modifiers):
            ob.modifiers.remove(md)
        ob.parent = sim
        ob.parent_type = "VERTEX_3"
        ob.parent_vertices = tuple(int(x) for x in tri[k])
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_basis = Matrix.Identity(4)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ob.matrix_parent_inverse = ob.evaluated_get(dg).matrix_world.inverted() @ keep_world
    return pieces


def bind(sc, ob, md, frame):
    """Blender only: modelling. Bind `ob`'s Surface Deform modifier `md` (made and set by the caller: its target,
    vertex group, sparse bind) on `frame` (where the scene is left); raises BuildError when Blender could not."""
    target = md.target
    bpy.context.scene.frame_set(int(frame))
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.surfacedeform_bind(modifier=md.name)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ob.evaluated_get(dg)
    if not md.is_bound:
        raise BuildError(f"cloth: {ob.name} could not be bound to {target.name}")
    return md
