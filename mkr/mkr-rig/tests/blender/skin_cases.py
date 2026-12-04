"""Cases for mkr-rig's `skin` module, written from Blender 4.2.3 (seeded: it writes the same cases again).

    bl -b --factory-startup --python skin_cases.py -- OUTDIR

A tube of rings along a chain of five bones (one not deforming, one off the chain), its vertex groups weighted at
awkward values (none, a group naming no bone, only a non-deforming bone, sums under and over 1e-4, zero weights,
sums far from 1), shape keys relative to the basis and to each other, one masked by a vertex group, one muted, one
past its slider's ends, one relative to itself, the basis's data moved off the mesh's own vertices; a second tube
without shape keys and not parented; a third with shape keys and no armature. Per configuration of the modifiers and
the keys (`case_<config>.json`) and per seeded pose (rotations to 180 degrees and past, translations, scales: none,
non-uniform, negative): what the skin module takes (the shape key blocks' settings and values, `show_only_shape_key`,
the modifiers' settings, per armature its world matrix, `pose_position` and bones with `use_deform`,
`bbone_segments`, `matrix_local` and the pose's `matrix`, the mesh object's world matrix) and what Blender
evaluates: `object.evaluated_get(depsgraph).to_mesh()`'s vertex positions and the evaluated object's `bound_box`.
A configuration Blender evaluates but the module refuses carries `expect_err`. The meshes' static data are in
`mesh_<object>/` (`mkmmd/blender/mesh_dump.py`).

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py skin` after it.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "mkmmd", "blender"))
import mesh_dump  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261205)


def g9(a):
    return [float(f"{x:.9g}") for x in np.asarray(a, np.float64).ravel()]


def rows(m):
    return g9([x for row in m for x in row])


# ------------------------------------------------------------------------------------------------------------ scene
def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def tube(name, rings=10, seg=9, length=4.0):
    """Rings along +Y round the bone chain, n-gon caps (one wound the other way)."""
    co = []
    for i in range(rings):
        y = length * i / (rings - 1)
        r = 0.45 + 0.1 * math.sin(1.7 * i)
        for j in range(seg):
            a = 2 * math.pi * j / seg + 0.13 * i
            co.append((r * math.cos(a) + 0.05 * i, y, r * math.sin(a)))
    co = (np.array(co) + RNG.normal(size=(len(co), 3)) * 0.02).tolist()
    faces = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j)
             for i in range(rings - 1) for j in range(seg)]
    faces.append(tuple(range(seg))[::-1])
    faces.append(tuple((rings - 1) * seg + j for j in range(seg)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(co, [], faces)
    me.update()
    return link(bpy.data.objects.new(name, me))


BONES = [  # name, head, tail, roll, parent, connected
    ("b0", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.3, None, False),
    ("b1", (0.0, 1.0, 0.0), (0.1, 2.0, 0.2), 0.0, "b0", True),
    ("b2", (0.1, 2.0, 0.2), (0.0, 3.0, -0.1), -1.2, "b1", True),
    ("b3", (0.0, 3.0, -0.1), (0.0, 4.0, 0.0), 0.7, "b2", True),
    ("b4", (0.5, 1.5, 0.0), (1.0, 2.5, 0.4), 2.0, "b0", False),
]


def rig(name):
    arm = bpy.data.armatures.new(name)
    ob = link(bpy.data.objects.new(name, arm))
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, head, tail, roll, parent, connected in BONES:
        eb = arm.edit_bones.new(bname)
        eb.head, eb.tail, eb.roll = head, tail, roll
        if parent:
            eb.parent = arm.edit_bones[parent]
            eb.use_connect = connected
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.bones["b3"].use_deform = False
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    ob.location = (0.3, -0.2, 0.5)
    ob.rotation_euler = (0.2, 0.1, -0.4)
    ob.scale = (1.1, 0.9, 1.3)
    return ob


def weigh(ob):
    """Vertex groups at awkward weights: `ghost` names no bone, `b3` a bone that does not deform."""
    names = ["b0", "b1", "b2", "b3", "b4", "ghost", "mask", "kmask"]
    vg = {n: ob.vertex_groups.new(name=n) for n in names}
    deforming = ["b0", "b1", "b2", "b4"]
    for i in range(len(ob.data.vertices)):
        r = RNG.random()
        if r < 0.08:
            entries = []
        elif r < 0.14:
            entries = [("ghost", 0.7)]
        elif r < 0.20:
            entries = [("b3", 0.9)]
        elif r < 0.24:
            entries = [("b0", 3e-5), ("b1", 4e-5)]
        elif r < 0.28:
            entries = [("b0", 6e-5), ("b2", 7e-5)]
        elif r < 0.31:
            entries = [("b1", 0.0), ("b4", 0.0)]
        elif r < 0.36:
            entries = [("ghost", 0.5), ("b0", 0.4), ("b3", 0.3)]
        else:
            k = int(RNG.integers(1, 5))
            pick = RNG.permutation(deforming)[:k]
            entries = [(str(b), float(RNG.uniform(0.01, 1.0))) for b in pick]
        for n, w in entries:
            vg[n].add([i], w, "REPLACE")
        for n, p in (("mask", 0.6), ("kmask", 0.5)):
            if RNG.random() < p:
                w = float(RNG.choice([0.0, 1.0, RNG.uniform(0, 1), RNG.uniform(0, 1)]))
                vg[n].add([i], w, "REPLACE")


def shape_keys(ob):
    """Relative keys: A on the basis, B on A, C masked by `kmask`, D muted, E past its slider's ends, F on itself,
    G on C masked by `mask`; the basis's data moved off the mesh's vertices."""
    n = len(ob.data.vertices)
    basis = ob.shape_key_add(name="Basis", from_mix=False)
    co = np.array([v.co for v in ob.data.vertices])
    blocks = {}
    for name in "ABCDEFG":
        kb = ob.shape_key_add(name=name, from_mix=False)
        kb.data.foreach_set("co", (co + RNG.normal(size=co.shape) * 0.15).astype(np.float32).ravel())
        blocks[name] = kb
    blocks["B"].relative_key = blocks["A"]
    blocks["C"].vertex_group = "kmask"
    blocks["D"].mute = True
    blocks["E"].slider_min, blocks["E"].slider_max = -1.0, 2.0
    blocks["F"].relative_key = blocks["F"]
    blocks["G"].relative_key = blocks["C"]
    blocks["G"].vertex_group = "mask"
    basis.data.foreach_set("co", (co + RNG.normal(size=co.shape) * 0.03).astype(np.float32).ravel())
    assert n == len(basis.data)


def armature_mod(ob, target, name="Armature"):
    m = ob.modifiers.new(name, "ARMATURE")
    m.object = target
    m.use_vertex_groups, m.use_bone_envelopes = True, False
    return m


# ------------------------------------------------------------------------------------------------------------ poses
def random_quat(most):
    axis = Vector(RNG.normal(size=3)).normalized()
    return Quaternion(axis, float(RNG.uniform(-most, most)))


def pose(arm, kind):
    """kind: `rigid` (rotations and translations), `turn` (the same with turns of 180 degrees and past), `scaled`
    (non-uniform scales), `flip` (turns and a negative scale)."""
    for pb in arm.pose.bones:
        pb.rotation_quaternion = random_quat(math.pi * 0.6)
        pb.location = RNG.normal(size=3) * 0.25
        pb.scale = (1, 1, 1)
        if kind == "scaled":
            pb.scale = RNG.uniform(0.7, 1.4, size=3)
    if kind in ("turn", "flip"):
        arm.pose.bones["b1"].rotation_quaternion = Quaternion(Vector((0.3, 0.2, 1.0)).normalized(), math.radians(179.9))
        # past half a turn: the quaternion's w negative
        arm.pose.bones["b4"].rotation_quaternion = Quaternion(Vector((1.0, -0.4, 0.1)).normalized(), math.radians(250))
    if kind == "flip":
        arm.pose.bones["b2"].scale = (1.0, -0.8, 1.2)


def key_values(ob):
    if not ob.data.shape_keys:
        return
    for kb in ob.data.shape_keys.key_blocks[1:]:
        kb.value = float(RNG.uniform(kb.slider_min, kb.slider_max))
    kbs = ob.data.shape_keys.key_blocks
    if "A" in kbs:
        kbs["E"].value = float(RNG.choice([-0.8, 1.7]))
        kbs["F"].value = 0.9


# ------------------------------------------------------------------------------------------------------------ cases
def record(ob, config, kind, expect_err):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    bound = [c[k] for c in ev.bound_box for k in range(3)]
    ev.to_mesh_clear()
    keys = None
    sk = ob.data.shape_keys
    if sk:
        keys = {
            "use_relative": sk.use_relative,
            "reference_key": sk.reference_key.name,
            "blocks": [{"name": kb.name, "value": g9([kb.value])[0], "relative_key": kb.relative_key.name,
                        "mute": kb.mute, "vertex_group": kb.vertex_group} for kb in sk.key_blocks],
        }
    mods, armatures = [], {}
    for m in ob.modifiers:
        d = {"name": m.name, "type": m.type, "show_viewport": m.show_viewport}
        if m.type == "ARMATURE":
            d.update({k: getattr(m, k) for k in ("use_vertex_groups", "use_bone_envelopes",
                                                  "use_deform_preserve_volume", "use_multi_modifier",
                                                  "vertex_group", "invert_vertex_group")})
            d["object"] = m.object.name if m.object else None
            a = m.object
            if a and a.name not in armatures:
                armatures[a.name] = {
                    "world": rows(a.matrix_world),
                    "pose_position": a.data.pose_position,
                    "bones": [{"name": b.name, "use_deform": b.use_deform, "bbone_segments": b.bbone_segments,
                               "matrix_local": rows(b.matrix_local), "matrix": rows(a.pose.bones[b.name].matrix)}
                              for b in a.data.bones],
                }
        mods.append(d)
    return {
        "config": config,
        "pose": kind,
        "expect_err": expect_err,
        "mesh": f"mesh_{ob.name}",
        "world": rows(ob.matrix_world),
        "keys": keys,
        "show_only_shape_key": ob.show_only_shape_key,
        "active_shape_key_index": ob.active_shape_key_index,
        "modifiers": mods,
        "armatures": armatures,
        "positions": g9(co),
        "bound_box": g9(bound),
    }


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = rig("rig")
    body = tube("body")
    weigh(body)
    shape_keys(body)
    body.parent = arm
    body.matrix_parent_inverse = Matrix.Translation((0.2, 0.0, -0.1)) @ Matrix.Rotation(0.3, 4, "Z")
    body.location = (0.05, 0.1, 0.0)
    armature_mod(body, arm)
    plain = tube("plain", rings=7, seg=6)
    weigh(plain)
    plain.location = (-1.0, 2.0, 0.5)
    plain.rotation_euler = (0.0, 0.5, 1.0)
    plain.scale = (1.0, -1.2, 0.8)
    armature_mod(plain, arm)
    keyonly = tube("keyonly", rings=5, seg=5)
    weigh(keyonly)
    shape_keys(keyonly)
    keyonly.location = (3.0, 0.0, 0.0)
    for ob in (body, plain, keyonly):
        mesh_dump.dump(ob, os.path.join(OUT, f"mesh_{ob.name}"))

    mod = body.modifiers["Armature"]

    def setting(**kw):
        old = {k: getattr(mod, k) for k in kw}
        return (lambda: [setattr(mod, k, v) for k, v in kw.items()],
                lambda: [setattr(mod, k, v) for k, v in old.items()])

    def obj(ob, **kw):
        old = {k: getattr(ob, k) for k in kw}
        return (lambda: [setattr(ob, k, v) for k, v in kw.items()],
                lambda: [setattr(ob, k, v) for k, v in old.items()])

    def second(**kw):
        def apply():
            m = armature_mod(body, arm, "Second")
            for k, v in kw.items():
                setattr(m, k, v)

        def undo():
            body.modifiers.remove(body.modifiers["Second"])
        return apply, undo

    def bbone():
        return (lambda: setattr(arm.data.bones["b2"], "bbone_segments", 4),
                lambda: setattr(arm.data.bones["b2"], "bbone_segments", 1))

    def keyset(**kw):
        sk = body.data.shape_keys
        old = {k: getattr(sk, k) for k in kw}
        return (lambda: [setattr(sk, k, v) for k, v in kw.items()],
                lambda: [setattr(sk, k, v) for k, v in old.items()])

    def both(a, b):
        return (lambda: (a[0](), b[0]()), lambda: (b[1](), a[1]()))

    def nothing():
        return (lambda: None, lambda: None)

    configs = [  # name, object, (apply, undo), expect_err, poses
        ("plain", body, nothing(), None, ("rigid", "turn", "scaled", "flip")),
        ("mask", body, setting(vertex_group="mask"), None, ("rigid", "scaled")),
        ("mask_invert", body, setting(vertex_group="mask", invert_vertex_group=True), None, ("rigid", "flip")),
        ("no_groups", body, setting(use_vertex_groups=False), None, ("rigid",)),
        ("preserve_volume", body, setting(use_deform_preserve_volume=True), None, ("rigid", "turn", "scaled")),
        ("preserve_volume_mask", body, setting(use_deform_preserve_volume=True, vertex_group="mask",
                                                invert_vertex_group=True), None, ("rigid", "turn")),
        ("envelope", body, setting(use_bone_envelopes=True), "envelope", ("rigid",)),
        ("rest", body, (lambda: setattr(arm.data, "pose_position", "REST"),
                        lambda: setattr(arm.data, "pose_position", "POSE")), None, ("rigid",)),
        ("hidden_modifier", body, setting(show_viewport=False), None, ("rigid",)),
        ("two_modifiers", body, second(vertex_group="kmask"), None, ("rigid", "scaled")),
        ("multi_modifier", body, second(use_multi_modifier=True), "multi", ("rigid",)),
        ("bbone", body, bbone(), "B-Bone", ("rigid",)),
        ("show_only", body, both(obj(body, show_only_shape_key=True), obj(body, active_shape_key_index=3)), None,
         ("rigid",)),
        ("show_only_masked", body, both(obj(body, show_only_shape_key=True), obj(body, active_shape_key_index=7)),
         None, ("rigid",)),
        ("show_only_basis", body, both(obj(body, show_only_shape_key=True), obj(body, active_shape_key_index=0)),
         None, ("rigid",)),
        ("show_only_muted", body, both(obj(body, show_only_shape_key=True), obj(body, active_shape_key_index=4)),
         None, ("rigid",)),
        ("absolute", body, keyset(use_relative=False), "absolute", ("rigid",)),
        ("unparented", plain, nothing(), None, ("rigid", "scaled", "flip")),
        ("unparented_volume", plain, (lambda: setattr(plain.modifiers[0], "use_deform_preserve_volume", True),
                                      lambda: setattr(plain.modifiers[0], "use_deform_preserve_volume", False)),
         None, ("rigid", "turn", "flip")),
        ("keys_only", keyonly, nothing(), None, ("rigid", "scaled")),
    ]
    for name, ob, (apply, undo), err, kinds in configs:
        if not kinds:
            continue
        cases = []
        apply()
        for kind in kinds:
            pose(arm, kind)
            key_values(ob)
            # preserve volume (dual quaternions) is refused: not at Blender's bits
            volume = any(m.type == "ARMATURE" and m.use_deform_preserve_volume for m in ob.modifiers)
            cases.append(record(ob, name, kind, err or ("preserve volume" if volume else None)))
        undo()
        with open(os.path.join(OUT, f"case_{name}.json"), "w") as fh:
            json.dump(cases, fh)
    # the keys' values at 0 and the blocks at awkward values: one case each on the plain configuration
    special = []
    for label, values in (("zero", {k: 0.0 for k in "ABCDEFG"}), ("one", {k: 1.0 for k in "ABCDEFG"})):
        pose(arm, "rigid")
        for k, v in values.items():
            body.data.shape_keys.key_blocks[k].value = v
        special.append(record(body, f"keys_{label}", "rigid", None))
    with open(os.path.join(OUT, "case_keys_values.json"), "w") as fh:
        json.dump(special, fh)
    bvh_cases()
    bits_cases()


def bits_cases():
    """Small meshes for Blender's own 32-bit arithmetic (`case_bits_*.json`, compared bit for bit): vertices with
    1, 2, 4 and 8 groups (weights not summing to 1, zero weights, groups naming no bone or a bone that does not
    deform), a rig of nine bones posed with turns, moves, non-uniform scales and the shear a turned child of a
    non-uniformly scaled parent gets; shape keys under the armature; object and armature at the origin, turned and
    moved, and 400 m out; probes where nothing deforms (no vertex groups) to see the spaces' round trip."""
    rng = np.random.default_rng(20261207)
    arm_data = bpy.data.armatures.new("bits_rig")
    arm = link(bpy.data.objects.new("bits_rig", arm_data))
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    heads = [(0, 0, 0), (0, 0.8, 0.1), (0.1, 1.7, 0.0), (0.0, 2.5, -0.2), (0.6, 0.9, 0.3), (1.1, 1.6, 0.2),
             (-0.6, 0.9, 0.0), (-1.2, 1.5, 0.4), (0.0, 3.2, 0.0)]
    parents = [None, 0, 1, 2, 1, 4, 1, 6, 3]
    for i, (h, par) in enumerate(zip(heads, parents)):
        eb = arm_data.edit_bones.new(f"c{i}")
        eb.head = h
        eb.tail = Vector(h) + Vector(rng.normal(size=3) * 0.2 + (0, 0.7, 0))
        eb.roll = float(rng.uniform(-3, 3))
        if par is not None:
            eb.parent = arm_data.edit_bones[f"c{par}"]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.bones["c8"].use_deform = False
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    # a strip of 2 x 24 vertices along the rig, quads between
    co = [(x, 0.15 * j, 0.3 * math.sin(j)) for j in range(24) for x in (-0.4, 0.4)]
    co = (np.array(co) + rng.normal(size=(len(co), 3)) * 0.05).tolist()
    faces = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(23)]
    me = bpy.data.meshes.new("bits_strip")
    me.from_pydata(co, [], faces)
    me.update()
    ob = link(bpy.data.objects.new("bits_strip", me))
    names = [f"c{i}" for i in range(9)] + ["ghost", "mask"]
    vg = {n: ob.vertex_groups.new(name=n) for n in names}
    deforming = [f"c{i}" for i in range(8)]
    for i in range(len(co)):
        k = [1, 2, 4, 8, 3, 1, 2, 4][i % 8]
        picks = list(rng.permutation(deforming)[:k])
        ws = rng.uniform(0.02, 1.0, size=k)
        if i % 5 == 1:
            ws[0] = 0.0  # a zero weight among the others
        if i % 7 == 2:
            picks.append("ghost")
            ws = np.append(ws, 0.6)
        if i % 9 == 3:
            picks.append("c8")
            ws = np.append(ws, 0.4)
        if i % 11 == 4:
            ws = ws * 3.7  # summing far over 1
        for n, w in zip(picks, ws):
            vg[n].add([i], float(min(w, 1.0)), "REPLACE")
        if rng.random() < 0.7:
            vg["mask"].add([i], float(rng.uniform(0, 1)), "REPLACE")
    ob.shape_key_add(name="Basis", from_mix=False)
    base = np.array([v.co for v in me.vertices])
    for name in ("s1", "s2", "s3"):
        kb = ob.shape_key_add(name=name, from_mix=False)
        kb.data.foreach_set("co", (base + rng.normal(size=base.shape) * 0.1).astype(np.float32).ravel())
    me.shape_keys.key_blocks["s2"].vertex_group = "mask"
    me.shape_keys.key_blocks["s3"].relative_key = me.shape_keys.key_blocks["s1"]
    mod = armature_mod(ob, arm)
    mesh_dump.dump(ob, os.path.join(OUT, "mesh_bits_strip"))

    def place(where):
        ob.parent = None
        ob.matrix_parent_inverse = Matrix()
        if where == "origin":
            arm.matrix_world = Matrix()
            ob.matrix_world = Matrix()
        elif where == "moved":
            arm.matrix_world = Matrix.LocRotScale(Vector((0.7, -1.3, 0.4)), Quaternion((0.9, 0.2, -0.3, 0.1)).normalized(),
                                                  Vector((1.2, 0.9, 1.1)))
            ob.matrix_world = Matrix.LocRotScale(Vector((-0.3, 0.5, 1.9)), Quaternion((0.8, -0.1, 0.4, 0.3)).normalized(),
                                                 Vector((0.8, 1.3, 1.0)))
        elif where == "parented":  # as a model is: the mesh a child of its armature, the same world matrix
            arm.matrix_world = Matrix.LocRotScale(Vector((2.5, 1.5, 0.0)), Quaternion((0.6, 0.0, 0.0, 0.8)).normalized(),
                                                  Vector((1.0, 1.0, 1.0)))
            ob.matrix_world = Matrix()
            ob.parent = arm
            ob.matrix_parent_inverse = arm.matrix_world.inverted()
        elif where == "far":
            arm.matrix_world = Matrix.LocRotScale(Vector((400.3, -380.7, 120.1)),
                                                  Quaternion((0.7, 0.1, 0.2, -0.6)).normalized(), Vector((1.0, 1.0, 1.0)))
            ob.matrix_world = arm.matrix_world.copy()
            ob.parent = arm
            ob.matrix_parent_inverse = arm.matrix_world.inverted()

    def pose_bits(kind):
        for pb in arm.pose.bones:
            pb.rotation_quaternion = random_quat(math.pi * 0.7)
            pb.location = rng.normal(size=3) * 0.2
            pb.scale = (1, 1, 1)
        if kind in ("scaled", "sheared"):
            for pb in arm.pose.bones:
                pb.scale = rng.uniform(0.6, 1.5, size=3)
        if kind == "sheared":  # a turned child under a non-uniformly scaled parent
            arm.pose.bones["c1"].scale = (2.0, 0.5, 1.0)
            arm.pose.bones["c4"].rotation_quaternion = Quaternion(Vector((1, 1, 0)).normalized(), 0.9)

    kbs = me.shape_keys.key_blocks
    configs = [  # name, use_vertex_groups, modifier vertex group, keys on
        ("plain", True, "", True),
        ("nokeys", True, "", False),
        ("masked", True, "mask", True),
        ("pass", False, "", True),
        ("pass_nokeys", False, "", False),
    ]
    for where in ("origin", "moved", "parented", "far"):
        place(where)
        for name, groups, mask, keys in configs:
            mod.use_vertex_groups = groups
            mod.vertex_group = mask
            cases = []
            for kind in ("rigid", "scaled", "sheared"):
                pose_bits(kind)
                for kb in kbs[1:]:
                    kb.value = float(rng.uniform(0.1, 1.0)) if keys else 0.0
                c = record(ob, f"bits_{where}_{name}", kind, None)
                c["mesh"] = "mesh_bits_strip"
                cases.append(c)
            with open(os.path.join(OUT, f"case_bits_{where}_{name}.json"), "w") as fh:
                json.dump(cases, fh)


def bvh_cases():
    """`BVHTree.FromPolygons` (`bvh_<mesh>.json`): per mesh its vertices and polygons, `all_triangles`, and per query
    what Blender returns (location, normal, index, distance, or nulls): `find_nearest(point, distance)` and
    `ray_cast(origin, direction, distance)` (directions of any length; limits, misses; rays through shared edges,
    vertices and doubled faces)."""
    from mathutils.bvhtree import BVHTree
    rng = np.random.default_rng(20261206)
    meshes = {}
    # non-planar quads and n-gon caps: a tube, its rings jittered
    ob = bpy.data.objects["body"]
    co = np.array([v.co for v in ob.data.vertices], np.float64) + rng.normal(size=(len(ob.data.vertices), 3)) * 0.05
    polys = [list(p.vertices) for p in ob.data.polygons]
    for p in polys:  # the n-gon caps flattened onto their mean plane (their quads stay bent)
        if len(p) > 4:
            q = co[p] - co[p].mean(0)
            normal = np.linalg.svd(q)[2][2]
            co[p] -= np.outer(q @ normal, normal)
    meshes["tube"] = (co, polys, False)
    # a flat grid of quads with a doubled quad (the same corners again) and a doubled triangle wound the other way
    n = 5
    g = np.array([(i * 0.5, j * 0.5, 0.0) for j in range(n) for i in range(n)], np.float64)
    quads = [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i] for j in range(n - 1) for i in range(n - 1)]
    quads += [quads[5][:], [quads[9][2], quads[9][1], quads[9][0]]]
    # beside it, tilted: an L (a concave hexagon), a dart concave at its corner 0 (cut along 0-2) and one concave at
    # its corner 3 (cut along 1-3)
    extra = np.array([(3, 0, 0), (4, 0, 0), (4, 0.4, 0), (3.4, 0.4, 0), (3.4, 1.5, 0), (3, 1.5, 0),
                      (5, 0, 0), (5.5, 0.8, 0), (5, 0.3, 0), (4.5, 0.8, 0),
                      (6, 0, 0), (6.6, 0.5, 0), (6, 1.0, 0), (6.2, 0.5, 0)], np.float64)
    turn = np.array(Matrix.Rotation(0.4, 3, Vector((1, 1, 0.2)).normalized()))
    extra = extra @ turn.T + (0.0, 0.0, 0.7)
    inner = np.array([(3.2, 1.2, 0), (3.7, 0.2, 0), (5, 0.15, 0), (4.8, 0.5, 0), (5.25, 0.45, 0), (6.1, 0.5, 0),
                      (6.4, 0.5, 0), (6.3, 0.2, 0)]) @ turn.T + (0.0, 0.0, 0.7)
    up = turn @ np.array((0.0, 0.0, 1.0))
    k = len(g)
    quads += [[k + i for i in range(6)], [k + 8, k + 9, k + 6, k + 7], [k + 10, k + 11, k + 12, k + 13]]
    g = np.vstack([g, extra])
    meshes["grid"] = (g, quads, False)
    # triangles only (`all_triangles`): a crumpled sheet
    t = np.array([(i * 0.4, j * 0.4, 0.0) for j in range(6) for i in range(6)], np.float64)
    t[:, 2] = rng.normal(size=len(t)) * 0.15
    tris = []
    for j in range(5):
        for i in range(5):
            a_, b_, c_, d_ = j * 6 + i, j * 6 + i + 1, (j + 1) * 6 + i + 1, (j + 1) * 6 + i
            tris += [[a_, b_, c_], [a_, c_, d_]]
    meshes["sheet"] = (t, tris, True)
    for name, (verts, polys, all_tri) in meshes.items():
        tree = BVHTree.FromPolygons(verts.tolist(), polys, all_triangles=all_tri)
        lo, hi = verts.min(0), verts.max(0)
        mid, size = (lo + hi) / 2, (hi - lo).max()

        def res(r):
            loc, nrm, idx, dist = r
            if loc is None:
                return None
            return {"location": g9(loc), "normal": g9(nrm), "index": idx, "distance": g9([dist])[0]}
        nearest, rays = [], []
        for k in range(60):
            p = mid + rng.normal(size=3) * size * (0.3 if k < 40 else 1.0)
            limit = None if k % 4 else float(rng.uniform(0.01, 0.5) * size)
            r = tree.find_nearest(Vector(p)) if limit is None else tree.find_nearest(Vector(p), limit)
            nearest.append({"point": g9(p), "distance": limit, "hit": res(r)})
        for k in range(80):
            o = mid + rng.normal(size=3) * size
            target = verts[rng.integers(len(verts))] + rng.normal(size=3) * size * 0.1
            if k < 10:  # straight through vertices and the middles of edges
                target = verts[rng.integers(len(verts))] if k < 5 else verts[polys[k][0]] / 2 + verts[polys[k][1]] / 2
            d = (target - o) * rng.uniform(0.3, 3.0)
            if k % 9 == 4:
                d = -d  # away from the mesh
            limit = None if k % 5 else float(rng.uniform(0.2, 1.5) * size)
            r = tree.ray_cast(Vector(o), Vector(d)) if limit is None else tree.ray_cast(Vector(o), Vector(d), limit)
            rays.append({"origin": g9(o), "direction": g9(d), "distance": limit, "hit": res(r)})
        if name == "grid":  # square onto the concave polygons, both sides
            for q in inner:
                for side in (1.0, -1.0):
                    o, d = q + up * side, -up * side
                    rays.append({"origin": g9(o), "direction": g9(d), "distance": None,
                                 "hit": res(tree.ray_cast(Vector(o), Vector(d)))})
        if name == "grid":  # straight down onto the doubled faces and the shared edges and vertices
            for x, y in ((0.75, 0.75), (1.25, 1.25), (0.5, 0.5), (0.5, 0.75), (0.75, 1.0), (1.6, 0.4), (1.2, 0.3)):
                for z in (1.0, -1.0):
                    o, d = (x, y, z), (0.0, 0.0, -z)
                    rays.append({"origin": [x, y, z], "direction": list(d), "distance": None,
                                 "hit": res(tree.ray_cast(Vector(o), Vector(d)))})
                    p = (x, y, z * 0.3)
                    nearest.append({"point": list(p), "distance": None, "hit": res(tree.find_nearest(Vector(p)))})
        with open(os.path.join(OUT, f"bvh_{name}.json"), "w") as fh:
            json.dump({"vertices": g9(verts), "polygons": polys, "all_triangles": all_tri,
                       "nearest": nearest, "rays": rays}, fh)


main()
