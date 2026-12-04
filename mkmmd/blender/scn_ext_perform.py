"""The perform group's Blender-only tooling and modelling (`ctx.sc.ext("perform")`, docs/native_build.md "Layer 3"):
code of build/strings.py and build/motion.py moved here as it was. Functions take `sc` first.

- `ring_material`, `shape_key`, `point_floats`: a string's coverage material, its shape keys and its `mk_u` vertex
  attribute (build/strings.py). Blender only: modelling (a native twin writes the same datablocks from the text).
- `motion_action`: a VMD motion made into actions for a model (build/motion.py's `[[motion]]`), the builder of the
  part `sc.part("motion", key, "mkmmd.blender.scn_ext_perform:motion_action", ...)`. Blender only: it runs mmd_tools'
  VMD import, becomes a part."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..core import footplant as FP
from . import scene as S
from .build import BuildError
from .build.motion import GROUPS, LOWER, UPPER


def ring_material(sc, mat, prefix, rim, rim_gain):
    """Put the coverage mix into a string material once (see the module docstring): alpha = 1 for a still string or any
    object without `mk_amp`, else c + (1 - c) RIM_GAIN rim on its front faces (0 on its back faces): c = min(1, 2 r / (pi
    a)) the middle of the band, a = mk_amp p(u), p(u) = sin(pi (u - u0) / (1 - u0)) on u0..1, rim = smoothstep of 1 - |N.I|
    over RIM (the edges, where the swing turns), times a faint shimmer (noise along u, phased by mk_phase); Transparent
    mixed in by 1 - alpha."""
    NODE, RIM, RIM_GAIN = prefix, rim, rim_gain        # the node names' prefix, the rim's 1 - |N.I| span and gain
    if not mat or not mat.use_nodes or mat.node_tree is None:
        return False
    nt = mat.node_tree
    if f"{NODE}_mix" in nt.nodes:
        return False
    outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
    if out is None or not out.inputs["Surface"].links:
        return False
    surface = out.inputs["Surface"].links[0].from_socket
    x0, y0 = out.location.x - 900.0, out.location.y - 500.0
    made = []

    def node(kind, name, dx, dy, **props):
        n = nt.nodes.new(kind)
        n.name = n.label = f"{NODE}_{name}"
        n.location = (x0 + dx, y0 + dy)
        for k, v in props.items():
            setattr(n, k, v)
        made.append(n)
        return n

    def attr(name, kind, dy):
        return node("ShaderNodeAttribute", name, 0.0, dy, attribute_type=kind, attribute_name=name).outputs["Fac"]

    def math_(op, a, b=None, dx=0.0, dy=0.0, clamp=False, c=None):
        n = node("ShaderNodeMath", f"{op.lower()}_{len(made)}", dx, dy, operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = float(v)
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    u, u0 = attr("mk_u", "GEOMETRY", 0.0), attr("mk_u0", "OBJECT", -160.0)
    amp, r0, ph = attr("mk_amp", "OBJECT", -320.0), attr("mk_r", "OBJECT", -480.0), attr("mk_phase", "OBJECT", -640.0)
    s = math_("DIVIDE", math_("SUBTRACT", u, u0, 200, 0), math_("MAXIMUM", math_("SUBTRACT", 1.0, u0, 200, -160), 1e-4, 380, -160),
              380, 0)
    inside = math_("MULTIPLY", math_("GREATER_THAN", s, -1e-6, 560, 80), math_("LESS_THAN", s, 1.000001, 560, -80), 740, 0)
    p = math_("MULTIPLY", math_("SINE", math_("MULTIPLY", math_("MINIMUM", math_("MAXIMUM", s, 0.0, 560, 240), 1.0, 740, 240),
                                              math.pi, 920, 240)), inside, 1100, 120)
    a = math_("MULTIPLY", amp, p, 1280, 0)
    geo = node("ShaderNodeNewGeometry", "geometry", 900.0, -500.0)
    dot = node("ShaderNodeVectorMath", "facing", 1100.0, -500.0, operation="DOT_PRODUCT")
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
    edge = math_("SUBTRACT", 1.0, math_("ABSOLUTE", dot.outputs["Value"], None, 1280, -500), 1460, -500)
    rim = node("ShaderNodeMapRange", "rim", 1640.0, -500.0, interpolation_type="SMOOTHSTEP")
    nt.links.new(edge, rim.inputs["Value"])
    rim.inputs["From Min"].default_value, rim.inputs["From Max"].default_value = RIM
    centre = math_("DIVIDE", math_("MULTIPLY", r0, 2.0 / math.pi, 1460, -320), math_("ADD", a, 1e-7, 1460, -160), 1640, -240,
                   clamp=True)                                              # the band's middle: 2 r / (pi a)
    cov = math_("MULTIPLY_ADD", math_("MULTIPLY", math_("SUBTRACT", 1.0, centre, 1820, -400), rim.outputs["Result"], 2000,
                                      -400), RIM_GAIN, 2180, -320, c=centre)   # denser toward the edges, where it turns
    noise = node("ShaderNodeTexNoise", "shimmer", 1640.0, -760.0, noise_dimensions="4D")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 1.0
    vec = node("ShaderNodeCombineXYZ", "shimmer_at", 1460.0, -760.0)
    nt.links.new(math_("MULTIPLY", u, 40.0, 1280, -760), vec.inputs["X"])
    nt.links.new(vec.outputs[0], noise.inputs["Vector"])
    nt.links.new(ph, noise.inputs["W"])
    shim = math_("MULTIPLY_ADD", noise.outputs["Fac"], 0.5, 2000, -600, c=0.75)      # about 0.85 .. 1.15
    still = math_("LESS_THAN", amp, 1e-6, 2000, 160)
    seen = math_("MULTIPLY", math_("MULTIPLY", cov, shim, 2360, -400, clamp=True),
                 math_("SUBTRACT", 1.0, geo.outputs["Backfacing"], 2180, -700), 2540, -400)
    alpha = math_("MAXIMUM", still, seen, 2720, -200)
    clear = node("ShaderNodeBsdfTransparent", "clear", 2720.0, 120.0)
    mix = node("ShaderNodeMixShader", "mix", 2900.0, 0.0)
    nt.links.new(alpha, mix.inputs["Fac"])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(surface, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):                   # sorted, smooth translucency (no dither grain)
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    return True


def shape_key(sc, ob, name, deltas_local, slider):
    """The shape key `name` of the mesh object `ob` (made from the basis when missing) at basis + `deltas_local` [V, 3]
    (object space), its slider 0 .. `slider`, its value 0. Blender only: modelling."""
    if ob.data.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    kb = ob.data.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
    basis = np.empty(3 * len(ob.data.vertices))
    ob.data.shape_keys.key_blocks[0].data.foreach_get("co", basis)
    kb.data.foreach_set("co", (basis.reshape(-1, 3) + deltas_local).ravel())
    kb.slider_min, kb.slider_max = 0.0, slider
    kb.value = 0.0
    return kb


def point_floats(sc, ob, name, values):
    """The FLOAT point attribute `name` of the mesh object `ob`'s mesh (made when missing) set to `values` [V]."""
    at = ob.data.attributes.get(name) or ob.data.attributes.new(name, "FLOAT", "POINT")
    at.data.foreach_set("value", np.asarray(values, np.float32))


def motion_action(member, path, key, legs, bones):
    """The VMD at `path` as actions for the cast member `member` (its root, armature and meshes): {"bone": the bone
    action (named `<key>_bone`; None when the VMD keys no bone), "range": its frame range as imported, "morph": the morph
    action or None, "legs": (sides, metres down, rests) of `follow_legs` when `legs` == "fk", else None, "masked": the
    bone action keeping the bones `bones` ("all": the bone action itself; `mask_action`)}. Blender only: mmd_tools'
    import, a part."""
    act, mact = import_vmd(member, path, key)
    out = {"bone": act, "morph": mact, "range": None, "legs": None, "masked": None}
    if act is None:
        return out
    out["range"] = tuple(act.frame_range)
    if legs == "fk":
        out["legs"] = follow_legs(act, member.arm)
    out["masked"] = mask_action(act, member.arm, bones)
    return out


def import_vmd(member, path, key):
    """VMD -> (bone action, morph action or None), detached from the model for NLA use. The member's IK is left as it
    was: mmd_tools switches a member's IK off for the whole scene (the IK constraints' influence) when the VMD's first
    frame turns it off, as FK motions (a BVH conversion's legs) do, which left the legs of every later stage without
    their IK; the switches the VMD keys are dropped too (nothing reads them during playback)."""
    root, arm = member.root, member.arm
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    bpy.context.view_layer.objects.active = root
    sc = bpy.context.scene
    keep = (sc.frame_start, sc.frame_end, sc.frame_current)
    prev = arm.animation_data.action if arm.animation_data else None
    if arm.animation_data:
        arm.animation_data.action = None
    toggles = {pb.name: pb.mmd_ik_toggle for pb in arm.pose.bones}
    influence = {(pb.name, c.name): c.influence for pb in arm.pose.bones for c in pb.constraints}
    sc.frame_current = 0                       # mmd_tools offsets imported keys by the current frame
    bpy.ops.mmd_tools.import_vmd(filepath=path, scale=0.08, bone_mapper="PMX", use_pose_mode=False,
                                 update_scene_settings=False, use_nla=False, create_new_action=True,
                                 log_level="ERROR")
    sc.frame_start, sc.frame_end, sc.frame_current = keep
    for name, on in toggles.items():
        pb = arm.pose.bones[name]
        if pb.mmd_ik_toggle != on:
            pb.mmd_ik_toggle = on              # its update sets the chain's constraints, which are restored next
    for (b, c), v in influence.items():
        arm.pose.bones[b].constraints[c].influence = v
    act = arm.animation_data.action if arm.animation_data else None
    if act:
        act.name = f"{key}_bone"
        act.use_fake_user = True
        for fc in [fc for fc in act.fcurves if fc.data_path.endswith(".mmd_ik_toggle")]:
            act.fcurves.remove(fc)
        near_rest(act)
    arm.animation_data.action = prev
    mact = None
    holders = S.morph_holders(arm)                 # the bound sliders' placeholder, or the meshes
    for mm in dict.fromkeys(holders + list(member.meshes)):   # mmd_tools keys the placeholder and every mesh
        sk = mm.data.shape_keys
        if sk and sk.animation_data and sk.animation_data.action:
            if mm in holders:
                mact = sk.animation_data.action
                mact.name = f"{key}_morph"
                mact.use_fake_user = True
            sk.animation_data.action = None
    return act, mact


def near_rest(act):
    """Turn every bone's quaternion track of `act` that sits on the far side of the rest (w below 0 over its keys) to
    the near side: the same rotations (q and -q are one), but a strip that blends with the rest pose or with another
    strip turns the short way. Blender blends quaternions component by component, and BVH conversions key whole tracks
    at w < 0, so a blend-in swung the neck and twisted the arms half a turn on the way."""
    tracks = {}
    for fc in act.fcurves:
        if fc.data_path.endswith(".rotation_quaternion"):
            tracks.setdefault(fc.data_path, {})[fc.array_index] = fc
    for fcs in tracks.values():
        w = fcs.get(0)
        if w is None or sum(k.co[1] for k in w.keyframe_points) >= 0.0:
            continue
        for fc in fcs.values():
            for k in fc.keyframe_points:
                k.co[1], k.handle_left[1], k.handle_right[1] = -k.co[1], -k.handle_left[1], -k.handle_right[1]
            fc.update()


def follow_legs(act, arm):
    """Key the leg IK bones of `act` where its own legs put the ankles (`legs = "fk"`): a motion that keys the legs'
    rotations and not their IK bones (FK legs, a BVH conversion's) then steps, kicks, turns and jumps as it was made,
    under the member's IK, where the IK would hold the feet where the IK bones are. Per frame the chain from the root to
    each ankle is posed from `act`'s keys (a bone it does not key at rest), and the IK bone goes with the ankle as one
    rigid body, keyed linear on every frame, so its child the toe IK brings the ankle's pitch along. A motion made on a
    body with other legs floats its feet above the floor or sinks them into it: when it keys both legs the whole body is
    moved down (the centre bone and the IK bones together, so the knees bend as the motion bends them) by how far the
    lower foot is above where it rests on the floor on the motion's lowest tenth of frames; and it slides a resting foot,
    which is held where it landed (core.footplant.plant). Constraints on the chain (a waist cancel's) are not followed.
    Returns (the sides keyed, metres moved down, the rests held per side); no sides when `act` keys no leg rotation."""
    sem = S.semantic_map(arm)
    fcs = {(fc.data_path, fc.array_index): fc for fc in act.fcurves}
    bones = arm.data.bones

    def keyed(name):
        return any(len(fcs[k].keyframe_points) > 1 for k in fcs if k[0] == f'pose.bones["{name}"].rotation_quaternion')

    def value(name, prop, i, f, rest):
        fc = fcs.get((f'pose.bones["{name}"].{prop}', i))
        return fc.evaluate(f) if fc else rest

    def posed(bone, f, memo):                      # the bone's pose matrix in the armature's space at frame f
        if bone is None:
            return Matrix()
        if bone.name not in memo:
            q = Quaternion([value(bone.name, "rotation_quaternion", i, f, 1.0 if i == 0 else 0.0) for i in range(4)])
            basis = Matrix.Translation(Vector([value(bone.name, "location", i, f, 0.0) for i in range(3)])) \
                @ q.normalized().to_matrix().to_4x4()
            memo[bone.name] = local_to_pose(bone, basis, posed(bone.parent, f, memo))
        return memo[bone.name]

    def local_to_pose(bone, m, parent_pose, invert=False):
        if bone.parent is None:
            return bone.convert_local_to_pose(m, bone.matrix_local, invert=invert)
        return bone.convert_local_to_pose(m, bone.matrix_local, parent_matrix=parent_pose,
                                          parent_matrix_local=bone.parent.matrix_local, invert=invert)

    legs = {}
    for side in ("L", "R"):
        names = [sem.get(f"{s}.{side}") for s in ("leg", "knee", "ankle", "leg_ik")]
        if None not in names and (keyed(names[0]) or keyed(names[1])):
            ankle, ik = bones[names[2]], bones[names[3]]
            legs[side] = (ankle, ik, ankle.matrix_local.inverted() @ ik.matrix_local)   # the IK bone on the ankle
    if not legs:
        return [], 0.0, {}
    center = bones.get(sem.get("center", ""))
    frames = range(int(act.frame_range[0]), int(act.frame_range[1] + 0.999) + 1)
    goals = {side: [] for side in legs}
    centers = []
    for f in frames:
        memo = {}
        for side, (ankle, ik, rigid) in legs.items():
            goals[side].append((posed(ankle, f, memo) @ rigid, posed(ik.parent, f, memo)))
        if center is not None:
            centers.append((posed(center, f, memo), posed(center.parent, f, memo)))
    above = sorted(min(goals[s][k][0].translation.z - legs[s][1].matrix_local.translation.z for s in legs)
                   for k in range(len(frames)))
    drop = above[int(0.1 * (len(above) - 1))] if centers and len(legs) == 2 else 0.0   # a foot left on its IK bone stands
    down = Matrix.Translation((0.0, 0.0, -drop))

    def key(bone, prop, vals, n):
        path = f'pose.bones["{bone.name}"].{prop}'
        for i in range(n):
            fc = fcs.get((path, i)) or act.fcurves.new(path, index=i, action_group=bone.name)
            fc.keyframe_points.clear()
            fc.keyframe_points.add(len(vals))
            fc.keyframe_points.foreach_set("co", [c for f, v in zip(frames, vals) for c in (f, v[i])])
            fc.keyframe_points.foreach_set("interpolation", [1] * len(vals))   # LINEAR
            fc.update()

    rests = {}
    for side, (_, ik, _) in legs.items():
        carried = center is not None and center in ik.parent_recursive   # moving the centre moves the IK bone's parent
        moved = [down @ goal for goal, _ in goals[side]]
        held, spans = FP.plant([m.translation for m in moved], ik.matrix_local.translation.z)
        rests[side] = len(spans)
        locs, quats, prev = [], [], None
        for m, (_, parent_pose), at in zip(moved, goals[side], held):
            m.translation = Vector(at)
            loc, q, _ = local_to_pose(ik, m, down @ parent_pose if carried else parent_pose, invert=True).decompose()
            if prev is not None and prev.dot(q) < 0.0:                   # the same hemisphere as the frame before
                q.negate()
            prev = q
            locs.append(loc)
            quats.append(q)
        key(ik, "location", locs, 3)
        key(ik, "rotation_quaternion", quats, 4)
    if centers and drop:
        key(center, "location", [local_to_pose(center, down @ m, p, invert=True).to_translation() for m, p in centers], 3)
    return sorted(legs), drop, rests


def _group(sem):
    """Body group stem of a semantic name: index2.L -> index, thumb_tip.R -> thumb, upper_body2 -> upper_body2."""
    stem = sem.split(".")[0]
    if stem in UPPER or stem in LOWER:
        return stem
    return stem.replace("_tip", "").rstrip("0123456789")


def mask_action(act, arm, which):
    """A copy of `act` keeping only the fcurves of the chosen bones: "all", a group (GROUPS: "upper", "lower", "arms")
    or a list of groups and bone names (semantic, Blender or PMX)."""
    if which == "all":
        return act
    inv = {b: _group(sem) for sem, b in S.semantic_map(arm).items()}
    names = [which] if isinstance(which, str) else list(which)
    if isinstance(which, str) and which not in GROUPS:
        raise BuildError(f"bones = {which!r}: all, {', '.join(GROUPS)} or a list")
    keep = set()
    for n in names:
        keep |= {b for b, stem in inv.items() if stem in GROUPS[n]} if n in GROUPS else {S.resolve_bone(arm, n)}
    new = act.copy()
    new.name = f"{act.name}_{which if isinstance(which, str) else 'sel'}"
    for fc in list(new.fcurves):
        dp = fc.data_path
        if dp.startswith('pose.bones["') and dp.split('"')[1] not in keep:
            new.fcurves.remove(fc)
    return new
