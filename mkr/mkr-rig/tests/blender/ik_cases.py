"""Blender's IK constraint (the standard solver) as cases for tests/ik.rs.

  bl -b --factory-startup --python ik_cases.py -- OUTDIR
      synthetic cases, seeded: chains of 1 to 4 bones and IK trees, targets in reach, at the edge and out of reach,
      with and without a pole, locks, limits, stiffness, influence, from several start poses.
  bl -b SCENE.blend --python ik_cases.py -- OUTDIR [--all ALLDIR]
      a saved scene's IK chains: for each kind of chain, frames spread over the scene, the chain's pose with its IK
      constraint muted (before IK) and as evaluated (after). With --all, every chain on every one of those frames
      goes to ALLDIR as well.
  bl -b SCENE.blend --python ik_cases.py -- OUTDIR --chains LABEL ARMATURE:OWNER:FRAME ...
      named chains on named frames (each muted alone for its pose before IK) to OUTDIR/scene_LABEL.json, the bones
      renamed.

A case is one armature's IK at one moment:
  bones: the bones the case's IK constraints own or move, each {name, parent (index in this list, -1 when its parent
    is `root_parent` or none), rest (bone.matrix_local), length (bone.length), pre (pose_bone.matrix with the case's
    IK constraints muted), post (as evaluated), lock, limit, min, max, stiffness, stretch}.
  root_parent: {rest, pre} of the parent of the bones whose parent is not in the list, or null.
  constraints: {owner (index), chain_count, use_tail, use_stretch, use_rotation, use_location, iterations, weight,
    orient_weight, influence, target, pole, pole_angle}: target and pole in armature space.
  expect: "ok", or the reason the module must return an error.
Matrices are 16 numbers in row-major order, armature space.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py ik` after it.
"""
import bpy, json, math, os, random, sys
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT = ARGS[0]
ALL = ARGS[ARGS.index("--all") + 1] if "--all" in ARGS else None


def f9(x):
    return float("%.9g" % x)


def rows(m):
    return [f9(x) for r in m for x in r]


def vec(v):
    return [f9(x) for x in v]


def update():
    bpy.context.view_layer.update()


def bone_entry(ob, name, index_of):
    pb = ob.pose.bones[name]
    b = pb.bone
    return {
        "name": name,
        "parent": index_of.get(b.parent.name, -1) if b.parent else -1,
        "rest": rows(b.matrix_local),
        "length": f9(b.length),
        "lock": [pb.lock_ik_x, pb.lock_ik_y, pb.lock_ik_z],
        "limit": [pb.use_ik_limit_x, pb.use_ik_limit_y, pb.use_ik_limit_z],
        "min": [f9(pb.ik_min_x), f9(pb.ik_min_y), f9(pb.ik_min_z)],
        "max": [f9(pb.ik_max_x), f9(pb.ik_max_y), f9(pb.ik_max_z)],
        "stiffness": [f9(pb.ik_stiffness_x), f9(pb.ik_stiffness_y), f9(pb.ik_stiffness_z)],
        "stretch": f9(pb.ik_stretch),
    }


def chain_of(ob, con, owner):
    """The bones an IK constraint moves, tip first."""
    pb = ob.pose.bones[owner]
    b = pb if con.use_tail else pb.parent
    out = []
    while b is not None:
        out.append(b.name)
        if con.chain_count and len(out) == con.chain_count:
            break
        b = b.parent
    return out


def target_point(ob, target, sub):
    """A constraint target's position (a bone target: its head) in `ob`'s armature space, from Blender's own 32-bit
    numbers in 64-bit arithmetic (mathutils would round again)."""
    if target is None:
        return None
    if target == ob and sub:
        return vec(ob.pose.bones[sub].matrix.translation)
    m = np.array(target.matrix_world, dtype=np.float64)
    if sub:
        m = m @ np.array(target.pose.bones[sub].matrix, dtype=np.float64)
    return vec(np.linalg.solve(np.array(ob.matrix_world, dtype=np.float64), m[:, 3])[:3])


def con_entry(ob, con, index_of, owner):
    return {
        "owner": index_of[owner],
        "chain_count": con.chain_count,
        "use_tail": con.use_tail,
        "use_stretch": con.use_stretch,
        "use_rotation": con.use_rotation,
        "use_location": con.use_location,
        "iterations": con.iterations,
        "weight": f9(con.weight),
        "orient_weight": f9(con.orient_weight),
        "influence": f9(con.influence),
        "target": target_point(ob, con.target, con.subtarget),
        "pole": target_point(ob, con.pole_target, con.pole_subtarget) if con.pole_target else None,
        "pole_angle": f9(con.pole_angle),
    }


def record(ob, cons, extra=None):
    """The case for the IK constraints `cons` [(owner, constraint)] of `ob` as it is now: muted, then as evaluated."""
    names = []
    for owner, con in cons:
        for n in list(reversed(chain_of(ob, con, owner))) + [owner]:
            if n not in names:
                names.append(n)
    # parents before children
    names.sort(key=lambda n: len(ob.pose.bones[n].parent_recursive))
    index_of = {n: i for i, n in enumerate(names)}
    bones = [bone_entry(ob, n, index_of) for n in names]
    outside = {ob.pose.bones[n].parent.name for n in names if ob.pose.bones[n].parent and ob.pose.bones[n].parent.name not in index_of}
    assert len(outside) <= 1, outside
    rp = outside.pop() if outside else None
    for _, con in cons:
        con.mute = True
    update()
    pre = {n: ob.pose.bones[n].matrix.copy() for n in names}
    pre_rp = ob.pose.bones[rp].matrix.copy() if rp else None
    pre_cons = [con_entry(ob, con, index_of, owner) for owner, con in cons]
    for _, con in cons:
        con.mute = False
    update()
    post_cons = [con_entry(ob, con, index_of, owner) for owner, con in cons]
    reads = 0.0     # how much muting moved what the chains read: their root's parent, targets and poles
    if rp:
        reads = max(reads, max(abs(a - b) for a, b in zip(rows(pre_rp), rows(ob.pose.bones[rp].matrix))))
    for a, b in zip(pre_cons, post_cons):
        for k in ("target", "pole"):
            if a[k] is not None:
                reads = max(reads, max(abs(x - y) for x, y in zip(a[k], b[k])))
    for i, n in enumerate(names):
        bones[i]["pre"] = rows(pre[n])
        bones[i]["post"] = rows(ob.pose.bones[n].matrix)
    case = {
        "bones": bones,
        "root_parent": {"name": rp, "rest": rows(ob.data.bones[rp].matrix_local), "pre": rows(pre_rp)} if rp else None,
        "constraints": post_cons,
        "armature_world": rows(ob.matrix_world),
        "muting_moved_reads": reads,
        "expect": "ok",
    }
    if extra:
        case.update(extra)
    return case


# ---------------------------------------------------------------------------------------------------------- synthetic

def rand_quat(rng, max_angle):
    axis = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
    return Quaternion(axis, rng.uniform(-max_angle, max_angle))


def rand_dir(rng):
    return Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for a in list(bpy.data.armatures):
        bpy.data.armatures.remove(a)


def build_rig(rng, layout, obj_xform=True, far=None):
    """An armature from `layout`: [(name, parent name or None, length, connected)], directions bending at random."""
    clear_scene()
    data = bpy.data.armatures.new("rig")
    ob = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(ob)
    if obj_xform:
        loc = Vector((rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-1, 1)))
        if far:
            loc += Vector((far, 0, 0))
        ob.matrix_world = Matrix.LocRotScale(loc, rand_quat(rng, math.pi), Vector((1, 1, 1)))
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    eb = data.edit_bones
    dirs = {}
    for name, parent, length, connected in layout:
        b = eb.new(name)
        if parent is None:
            head = Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)))
            d = rand_dir(rng)
        else:
            p = eb[parent]
            head = p.tail.copy() if connected else p.tail + rand_dir(rng) * rng.uniform(0.03, 0.15)
            d = (rand_quat(rng, 1.0) @ dirs[parent]).normalized()
        b.head = head
        b.tail = head + d * length
        b.roll = rng.uniform(-math.pi, math.pi)
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connected
        dirs[name] = d
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return ob


def empty(name, ob, p_arm):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = ob.matrix_world @ p_arm
    return e


def chain_layout(rng, n, base, connect_p=0.7):
    lay = []
    if base:
        lay.append(("base", None, rng.uniform(0.2, 0.5), False))
    prev = "base" if base else None
    for i in range(n):
        name = f"b{i}"
        lay.append((name, prev, rng.uniform(0.3, 1.0), prev is not None and rng.random() < connect_p))
        prev = name
    return lay


def pose_rig(rng, ob, how, names):
    for n in names:
        pb = ob.pose.bones[n]
        if how == "rest":
            continue
        if how == "random":
            pb.rotation_quaternion = rand_quat(rng, 0.8)
        elif how == "wild":
            pb.rotation_quaternion = rand_quat(rng, 2.8)
        elif how == "small":
            pb.rotation_quaternion = rand_quat(rng, 0.15)
    if "base" in ob.pose.bones and how != "rest":
        ob.pose.bones["base"].rotation_quaternion = rand_quat(rng, 1.2)
        ob.pose.bones["base"].location = Vector([rng.uniform(-0.2, 0.2) for _ in range(3)])


def reach_of(ob, chain):
    """The chain's root head (posed) and the sum of its posed segment extents, armature space."""
    root = ob.pose.bones[chain[-1]]
    total = 0.0
    for n in chain:
        pb = ob.pose.bones[n]
        total += pb.bone.length * pb.matrix.col[1].xyz.length
        if pb.parent and n != chain[-1]:
            total += (pb.head - pb.parent.tail).length
    return root.head.copy(), total


def place(rng, ob, chain, where, tgt):
    update()
    head, reach = reach_of(ob, chain)
    d = rand_dir(rng)
    if where == "tip":      # a few millimetres off where the chain's end is
        tgt.location = ob.matrix_world @ (ob.pose.bones[chain[0]].tail + d * reach * 0.004)
        return head, reach, d
    dist = {"in": rng.uniform(0.25, 0.85), "edge": 0.999, "out": rng.uniform(1.2, 1.8), "near": rng.uniform(0.02, 0.1)}[where] * reach
    tgt.location = ob.matrix_world @ (head + d * dist)
    return head, reach, d


def ik(ob, owner, tgt, n, iterations=500, pole=None, pole_angle=0.0, use_tail=True, use_stretch=True, weight=1.0,
       influence=1.0, use_location=True, use_rotation=False):
    c = ob.pose.bones[owner].constraints.new("IK")
    c.target = tgt
    c.chain_count = n
    c.iterations = iterations
    c.use_tail = use_tail
    c.use_stretch = use_stretch
    c.weight = weight
    c.influence = influence
    c.use_location = use_location
    c.use_rotation = use_rotation
    if pole is not None:
        c.pole_target = pole
        c.pole_angle = pole_angle
    return c


KNEE = dict(limit=(True, True, True), min=(0.0, 0.0, 0.0), max=(math.pi, 0.0, 0.0))


def joint(ob, name, lock=None, limit=None, min=None, max=None, stiffness=None, stretch=None):
    pb = ob.pose.bones[name]
    if lock:
        pb.lock_ik_x, pb.lock_ik_y, pb.lock_ik_z = lock
    if limit:
        pb.use_ik_limit_x, pb.use_ik_limit_y, pb.use_ik_limit_z = limit
    if min:
        pb.ik_min_x, pb.ik_min_y, pb.ik_min_z = min
    if max:
        pb.ik_max_x, pb.ik_max_y, pb.ik_max_z = max
    if stiffness:
        pb.ik_stiffness_x, pb.ik_stiffness_y, pb.ik_stiffness_z = stiffness
    if stretch is not None:
        pb.ik_stretch = stretch


def chain_case(rng, name, n, where="in", base=True, pose="random", pole=False, pole_angle=None, joints=None,
               iterations=500, connect_p=0.7, expect="ok", scale=None, far=None, limit_after=False, **kw):
    ob = build_rig(rng, chain_layout(rng, n, base, connect_p), far=far)
    names = [f"b{i}" for i in range(n)]
    pose_rig(rng, ob, pose, names)
    if scale:
        ob.pose.bones[scale[0]].scale = scale[1]
    for bname, j in (joints or {}).items():
        joint(ob, bname, **j)
    tgt = empty("goal", ob, Vector())
    use_tail = kw.get("use_tail", True)
    tip = names[-1]
    chain = list(reversed(names)) if use_tail else list(reversed(names[:-1]))
    pole_ob = None
    if pole:
        pole_ob = empty("pole", ob, Vector())
    c = ik(ob, tip, tgt, kw.pop("chain_count", len(chain)), iterations=iterations, pole=pole_ob,
           pole_angle=pole_angle if pole_angle is not None else rng.uniform(-math.pi, math.pi), **kw)
    if limit_after:
        # a Limit Rotation after the IK on every bone of the chain, which the solve leaves
        for bname in names:
            lim = ob.pose.bones[bname].constraints.new("LIMIT_ROTATION")
            lim.owner_space = "LOCAL"
            lim.use_limit_x = lim.use_limit_z = True
            lim.min_x, lim.max_x, lim.min_z, lim.max_z = -0.2, 0.1, -0.1, 0.15
    c.mute = True
    head, reach, d = place(rng, ob, chain, where, tgt)
    if pole_ob is not None:
        side = d.orthogonal().normalized()
        side = Quaternion(d, rng.uniform(-math.pi, math.pi)) @ side
        pole_ob.location = ob.matrix_world @ (head + d * reach * rng.uniform(0.2, 0.6) + side * reach * rng.uniform(0.3, 1.0))
    c.mute = False
    case = record(ob, [(tip, c)], {"name": name, "expect": expect})
    return case


def tree_case(rng, name, kind, where="in", pose="random", zero=None):
    """IK constraints whose chains end on the same root bone. `zero`: the constraint whose influence is 0 (Blender
    builds its trees without it)."""
    iterations = [300, 200, 250]
    if kind == "fork":
        lay = [("base", None, 0.4, False), ("r", "base", 0.5, True), ("a0", "r", 0.6, True), ("a1", "a0", 0.5, True),
               ("c0", "r", 0.6, False), ("c1", "c0", 0.5, True)]
        owners = [("a1", 3), ("c1", 3)]
    elif kind == "fork3":   # a short chain, a longer one over it, and a branch
        lay = [("base", None, 0.4, False), ("r", "base", 0.5, True), ("a0", "r", 0.6, True), ("a1", "a0", 0.5, True),
               ("c0", "r", 0.6, False), ("c1", "c0", 0.5, True)]
        owners = [("a0", 2), ("a1", 3), ("c1", 3)]
    else:   # nested: one chain inside the other
        lay = [("base", None, 0.4, False), ("r", "base", 0.5, True), ("a0", "r", 0.6, True), ("a1", "a0", 0.5, True)]
        owners = [("a1", 3), ("a0", 2)]
    if zero is not None:
        iterations = [20, 300, 250]
    ob = build_rig(rng, lay)
    pose_rig(rng, ob, pose, [l[0] for l in lay[1:]])
    if zero is not None:
        joint(ob, "c0", lock=(True, True, True))   # a locked bone comes out at rest when a tree holds it
    cons = []
    for i, (owner, n) in enumerate(owners):
        t = empty(f"goal{i}", ob, Vector())
        c = ik(ob, owner, t, n, iterations=iterations[i])
        c.mute = True
        cons.append((owner, c, t))
    for owner, c, t in cons:
        place(rng, ob, chain_of(ob, c, owner), where, t)
    for i, (owner, c, t) in enumerate(cons):
        c.mute = False
        if i == zero:
            c.influence = 0.0
    return record(ob, [(o, c) for o, c, _ in cons], {"name": name})


def synthetic(outdir):
    rng = random.Random(20261204)
    files = {}

    def add(file, case):
        files.setdefault(file, []).append(case)

    # one bone: points its tail at the target
    for i, (where, pose) in enumerate([("in", "random"), ("edge", "random"), ("out", "wild"), ("near", "random"),
                                       ("out", "rest"), ("in", "wild")]):
        add("chain1", chain_case(rng, f"chain1_{where}_{pose}_{i}", 1, where, pose=pose, base=i % 2 == 0))
    for i, it in enumerate([1, 2, 5, 12]):
        add("chain1", chain_case(rng, f"chain1_iter{it}", 1, "out", pose="wild", iterations=it))
    # two bones
    for i, (where, pose) in enumerate([("in", "random"), ("edge", "random"), ("out", "random"), ("in", "wild"),
                                       ("in", "rest"), ("near", "random"), ("in", "small")]):
        add("chain2", chain_case(rng, f"chain2_{where}_{pose}_{i}", 2, where, pose=pose, base=i != 4))
    for i, it in enumerate([1, 3, 10, 30]):
        add("chain2", chain_case(rng, f"chain2_iter{it}", 2, "in", iterations=it))
    # a hinge knee as imported MMD rigs have it: x within [0, 180 degrees], y and z held at 0
    for i, (where, pose) in enumerate([("in", "rest"), ("in", "random"), ("out", "random"), ("edge", "small"),
                                       ("in", "small"), ("near", "random")]):
        add("knee", chain_case(rng, f"knee_{where}_{pose}_{i}", 2, where, pose=pose, joints={"b1": KNEE}, iterations=250))
    for i, where in enumerate(["in", "out"]):
        add("knee", chain_case(rng, f"knee_revolute_{where}_{i}", 2, where, joints={"b1": dict(lock=(False, True, True))}))
        add("knee", chain_case(rng, f"knee_revolute_limit_{where}_{i}", 2, where,
                               joints={"b1": dict(lock=(False, True, True), limit=(True, False, False), min=(-0.2, 0, 0), max=(1.5, 0, 0))}))
    # three and four bones, with and without a pole; the middle bone of three locked as a twist bone is
    for i, (where, pole, lock_mid) in enumerate([("in", True, True), ("in", True, False), ("edge", True, True),
                                                 ("out", True, True), ("in", False, False), ("in", False, True),
                                                 ("near", True, True), ("in", True, True), ("out", False, False)]):
        joints = {"b1": dict(lock=(True, True, True))} if lock_mid else None
        pa = [2.94, -2.948, 0.0, math.pi / 2, None, None, 1.0, -0.4, None][i]
        add("chain3", chain_case(rng, f"chain3_{where}_{'pole' if pole else 'free'}_{'twist' if lock_mid else 'open'}_{i}",
                                 3, where, pole=pole, pole_angle=pa, joints=joints))
    for i, (where, pole) in enumerate([("in", True), ("in", False), ("out", True), ("edge", False)]):
        add("chain4", chain_case(rng, f"chain4_{where}_{'pole' if pole else 'free'}_{i}", 4, where, pole=pole))
    add("chain4", chain_case(rng, "chain4_pole_noparent", 4, "in", base=False, pole=True))
    # locks: every combination of free axes
    locks = {"swing_xz": (False, True, False), "elbow_xy": (False, False, True), "elbow_zy": (True, False, False),
             "twist_y": (True, False, True), "hinge_z": (True, True, False), "hinge_x": (False, True, True),
             "fixed": (True, True, True)}
    for i, (tag, lock) in enumerate(locks.items()):
        add("locks", chain_case(rng, f"lock_{tag}_{i}", 2, "in", joints={"b1": dict(lock=lock), "b0": dict(lock=lock if i % 2 else None)}))
    # limits
    lim = [
        ("sphere_xz", dict(limit=(True, False, True), min=(-0.5, 0, -0.3), max=(0.4, 0, 0.6))),
        ("sphere_y", dict(limit=(False, True, False), min=(0, -0.3, 0), max=(0, 0.2, 0))),
        ("sphere_x", dict(limit=(True, False, False), min=(-0.3, 0, 0), max=(0.5, 0, 0))),
        ("sphere_xyz", dict(limit=(True, True, True), min=(-0.6, -0.4, -0.5), max=(0.7, 0.3, 0.2))),
        ("swing_x", dict(lock=(False, True, False), limit=(True, False, False), min=(-0.3, 0, 0), max=(0.4, 0, 0))),
        ("swing_xz", dict(lock=(False, True, False), limit=(True, False, True), min=(-0.3, 0, -0.5), max=(0.4, 0, 0.2))),
        ("hinge_z", dict(lock=(True, True, False), limit=(False, False, True), min=(0, 0, -0.4), max=(0, 0, 0.3))),
        ("twist_y", dict(lock=(True, False, True), limit=(False, True, False), min=(0, -0.2, 0), max=(0, 0.3, 0))),
        ("elbow_xy", dict(lock=(False, False, True), limit=(True, True, False), min=(-0.3, -0.2, 0), max=(0.5, 0.25, 0))),
    ]
    for i, (tag, j) in enumerate(lim):
        add("limits", chain_case(rng, f"limit_{tag}_{i}", 2, ["in", "out"][i % 2], joints={"b1": j, "b0": j if tag == "sphere_xyz" else {}}))
    # stiffness, use_tail off, weight, influence, scale, iterations, chain_count 0
    add("options", chain_case(rng, "stiff_half", 2, "in", joints={"b0": dict(stiffness=(0.5, 0.5, 0.5))}))
    add("options", chain_case(rng, "stiff_mixed", 3, "in", joints={"b1": dict(stiffness=(0.9, 0.0, 0.3))}))
    add("options", chain_case(rng, "stiff_full", 2, "out", joints={"b0": dict(stiffness=(1.0, 1.0, 1.0))}))
    add("options", chain_case(rng, "no_tail", 3, "in", use_tail=False))
    add("options", chain_case(rng, "no_tail_pole", 4, "in", use_tail=False, pole=True))
    add("options", chain_case(rng, "weight_half", 2, "in", weight=0.5))
    add("options", chain_case(rng, "influence_0_3", 2, "in", influence=0.3))
    add("options", chain_case(rng, "influence_0_3_chain1", 1, "out", influence=0.3))
    add("options", chain_case(rng, "influence_0_3_pole", 3, "in", pole=True, influence=0.3))
    add("options", chain_case(rng, "influence_0_8_pole_twist", 3, "in", pole=True, influence=0.8,
                              joints={"b1": dict(lock=(True, True, True))}))
    add("options", chain_case(rng, "pose_scale", 2, "in", scale=("b0", Vector((1.5, 1.5, 1.5)))))
    add("options", chain_case(rng, "pose_scale_uneven", 2, "in", scale=("b1", Vector((0.7, 1.3, 1.1)))))
    add("options", chain_case(rng, "chain_count_0", 3, "in", chain_count=0))
    add("options", chain_case(rng, "chain_count_short", 3, "in", chain_count=2))
    add("options", chain_case(rng, "no_location", 2, "in", use_location=False))
    add("options", chain_case(rng, "stretch", 2, "out", joints={"b0": dict(stretch=0.5)}, expect="stretch"))
    add("options", chain_case(rng, "rotation", 2, "in", use_rotation=True, expect="use_rotation"))
    add("options", chain_case(rng, "limit_rotation_after_ik", 2, "in", limit_after=True))
    add("options", chain_case(rng, "limit_rotation_after_ik_pole", 3, "in", pole=True, limit_after=True))
    # the same rig at the world's origin and 430 m from it: Blender computes an IK goal in world space in 32-bit
    # floats, so its answer for the far one differs by that rounding (ours does not: it works in armature space)
    for i, (n, where, pole, pose) in enumerate([(1, "tip", False, "random"), (1, "out", False, "random"),
                                                (2, "in", False, "random"), (2, "tip", False, "small"),
                                                (3, "in", True, "random"), (3, "tip", True, "small")]):
        seed = rng.randrange(1 << 30)
        joints = {"b1": dict(lock=(True, True, True))} if n == 3 else None
        for far in (None, 430.0):
            add("far", chain_case(random.Random(seed), f"pair{i}_chain{n}_{where}_{pose}_{'far' if far else 'near'}", n, where,
                                  pose=pose, pole=pole, far=far, joints=joints))
    # trees
    for i, (kind, where) in enumerate([("fork", "in"), ("fork", "out"), ("nested", "in")]):
        add("trees", tree_case(rng, f"tree_{kind}_{where}_{i}", kind, where))
    # a constraint at influence 0 in a tree with others: Blender builds the trees without it
    for i, (kind, zero) in enumerate([("fork", 1), ("fork", 0), ("fork3", 0), ("fork3", 2)]):
        add("trees", tree_case(rng, f"tree_{kind}_zero{zero}_{i}", kind, "in", zero=zero))

    os.makedirs(outdir, exist_ok=True)
    for file, cases in files.items():
        path = os.path.join(outdir, f"synthetic_{file}.json")
        with open(path, "w") as f:
            json.dump(cases, f, separators=(",", ":"))
        print("IKCASES", path, len(cases), os.path.getsize(path))


# ---------------------------------------------------------------------------------------------------------- the scene

def kind_of(con, owner_pb, ob):
    chain = chain_of(ob, con, owner_pb.name)
    pole = "pole" if con.pole_target else "free"
    lim = "limits" if any(any((ob.pose.bones[n].use_ik_limit_x, ob.pose.bones[n].use_ik_limit_y, ob.pose.bones[n].use_ik_limit_z)) for n in chain) else ""
    lock = "locks" if any(any((ob.pose.bones[n].lock_ik_x, ob.pose.bones[n].lock_ik_y, ob.pose.bones[n].lock_ik_z)) for n in chain) else ""
    return "_".join(x for x in (f"chain{len(chain)}", f"it{con.iterations}", pole, lim, lock) if x)


def scene_cases(outdir, alldir):
    sc = bpy.context.scene
    chains = []    # (kind, armature, owner, constraint)
    for ob in bpy.data.objects:
        if ob.type != "ARMATURE":
            continue
        for pb in ob.pose.bones:
            for c in pb.constraints:
                if c.type == "IK" and not c.mute:
                    chains.append((kind_of(c, pb, ob), ob, pb.name, c))
    kinds = {}
    for ch in chains:
        kinds.setdefault(ch[0], []).append(ch)
    # a chain reads its root's parent, its target and its pole: the chains those hang from are muted in an earlier
    # pass than it (a layer), so that its pose before IK is read with every chain it reads solved
    def reads(ob, owner, c):
        found = []
        root = ob.pose.bones[chain_of(ob, c, owner)[-1]]
        if root.parent:
            found.append(root.parent)
        for t, sub in ((c.target, c.subtarget), (c.pole_target, c.pole_subtarget)):
            if t == ob and sub:
                found.append(ob.pose.bones[sub])
        names = set()
        for pb in found:
            while pb is not None:
                names.add(pb.name)
                pb = pb.parent
        return names

    bones_of = [set(chain_of(ob, c, owner)) for kind, ob, owner, c in chains]
    read_of = [reads(ob, owner, c) for kind, ob, owner, c in chains]
    layer = [0] * len(chains)
    for _ in range(len(chains)):
        for i, a in enumerate(chains):
            for j, b in enumerate(chains):
                if i != j and a[1] == b[1] and bones_of[j] & read_of[i]:
                    layer[i] = max(layer[i], layer[j] + 1)
    print("IKLAYERS", sorted(set(layer)))

    frames = [round(sc.frame_start + (sc.frame_end - sc.frame_start) * (i + 0.5) / 16) for i in range(16)]
    # a keyed influence: frames where it is between 0 and 1 too
    partial = []
    for kind, ob, owner, c in chains:
        ad = ob.animation_data
        fc = ad.action.fcurves.find(f'pose.bones["{owner}"].constraints["{c.name}"].influence') if ad and ad.action else None
        if fc:
            for f in range(sc.frame_start, sc.frame_end + 1):
                v = fc.evaluate(f)
                if 0.02 < v < 0.98:
                    partial.append(f)
    partial = sorted(set(partial))
    if partial:
        frames = sorted(set(frames + [partial[int(i * (len(partial) - 1) / 5)] for i in range(6)]))
    print("IKFRAMES", frames)
    picked = {k: [] for k in kinds}
    every = {k: [] for k in kinds}
    for fi, frame in enumerate(frames):
        sc.frame_set(frame)
        for lay in sorted(set(layer)):
            todo = [ch for ch, l in zip(chains, layer) if l == lay]
            # mute the layer's chains together (one evaluation), then read each
            for kind, ob, owner, c in todo:
                c.mute = True
            update()
            pre = {}
            for kind, ob, owner, c in todo:
                names = chain_of(ob, c, owner)
                rp = ob.pose.bones[names[-1]].parent
                pre[(ob.name, owner)] = ({n: ob.pose.bones[n].matrix.copy() for n in names},
                                         rp.matrix.copy() if rp else None,
                                         con_entry(ob, c, {owner: 0}, owner))
            for kind, ob, owner, c in todo:
                c.mute = False
            update()
            for kind, ob, owner, c in todo:
                names = list(reversed(chain_of(ob, c, owner)))
                index_of = {n: i for i, n in enumerate(names)}
                bones = [bone_entry(ob, n, index_of) for n in names]
                pm, prp, pc = pre[(ob.name, owner)]
                rp = ob.pose.bones[names[0]].parent
                con = con_entry(ob, c, index_of, owner)
                reads = 0.0
                if rp:
                    reads = max(abs(a - b) for a, b in zip(rows(prp), rows(rp.matrix)))
                for k in ("target", "pole"):
                    if con[k] is not None:
                        reads = max(reads, max(abs(x - y) for x, y in zip(con[k], pc[k])))
                for i, n in enumerate(names):
                    bones[i]["pre"] = rows(pm[n])
                    bones[i]["post"] = rows(ob.pose.bones[n].matrix)
                case = {"name": f"{kind}_{frame}", "kind": kind, "frame": frame, "bones": bones,
                        "root_parent": {"name": rp.name, "rest": rows(rp.bone.matrix_local), "pre": rows(prp)} if rp else None,
                        "constraints": [con], "armature_world": rows(ob.matrix_world),
                        "muting_moved_reads": reads, "expect": "ok"}
                every[kind].append(case)
        for kind, lst in kinds.items():
            mine = [c for c in every[kind] if c["frame"] == frame]
            pick = mine[fi % len(mine)]
            picked[kind].append(json.loads(json.dumps(pick)))
        print("IKFRAME", frame, flush=True)
    print("IKREADS muting a chain moved what it reads by at most",
          max(c["muting_moved_reads"] for cases in every.values() for c in cases))
    os.makedirs(outdir, exist_ok=True)
    for kind, cases in picked.items():
        for i, case in enumerate(cases):     # made-up bone names
            for j, b in enumerate(case["bones"]):
                b["name"] = f"b{len(case['bones']) - 1 - j}"
            if case["root_parent"]:
                case["root_parent"]["name"] = "base"
        path = os.path.join(outdir, f"scene_{kind}.json")
        with open(path, "w") as f:
            json.dump(cases, f, separators=(",", ":"))
        print("IKCASES", path, len(cases), os.path.getsize(path))
    if alldir:
        os.makedirs(alldir, exist_ok=True)
        for kind, cases in every.items():
            path = os.path.join(alldir, f"scene_{kind}.json")
            with open(path, "w") as f:
                json.dump(cases, f, separators=(",", ":"))
            print("IKCASES", path, len(cases), os.path.getsize(path))


def chain_cases(outdir, label, specs):
    cases = []
    for spec in specs:
        arm, owner, frame = spec.rsplit(":", 2)
        ob = bpy.data.objects[arm]
        bpy.context.scene.frame_set(int(frame))
        con = [c for c in ob.pose.bones[owner].constraints if c.type == "IK" and not c.mute][0]
        case = record(ob, [(owner, con)], {"name": f"{label}_{frame}", "kind": label, "frame": int(frame)})
        n = len(case["bones"])
        for j, b in enumerate(case["bones"]):     # made-up bone names
            b["name"] = f"b{n - 1 - j}"
        if case["root_parent"]:
            case["root_parent"]["name"] = "base"
        cases.append(case)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"scene_{label}.json")
    with open(path, "w") as f:
        json.dump(cases, f, separators=(",", ":"))
    print("IKCASES", path, len(cases), os.path.getsize(path))


if "--chains" in ARGS:
    i = ARGS.index("--chains")
    chain_cases(OUT, ARGS[i + 1], ARGS[i + 2:])
elif bpy.data.filepath:
    scene_cases(OUT, ALL)
else:
    synthetic(OUT)
