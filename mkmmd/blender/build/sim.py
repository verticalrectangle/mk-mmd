"""sim: secondary motion (hair, ears, tails, skirts, ribbons) solved by mkmmd.solvers.strands and baked to keys.

[sim.<cast>] keys
  families = [...]            chain families to simulate (default: the hair families, ears and tails the rig has)
  params = {family: {...}}    solver parameters per family: sag = [root, tip] deg, drag, zeta, radius, radius_max,
                              friction, wind_drag, lateral, shear, inertia, bend_max (docs: mkmmd/solvers/strands.py)
  colliders = "set" | [...]   scene collider specs or a [colliders] set (docs/design.md: Colliders)
  props = true                add every prop card's colliders (seats, doors, dash, wheel...)
  fingers = true              finger and palm capsules of every cast member
  floor = true                ground height in metres: true = the ground at z 0 (default), a number = that height, false = no floor
  wind = {direction, speed, exposure, gust, gust_period, turbulence, scale, seed, carrier = "car"}: with a carrier,
         the vehicle's velocity enters the air (exposure: the share of its motion the air does not follow); `speed`
         [[t, v], ...] and `direction` [[t, x, y, z], ...] may be keys on clip seconds (the air past a body that flies:
         rising, slowing, turning; linear between, held outside)
  use_masks = false, anchor_free = 0.25, substeps = 10, settle_s = 1.5, engine = "auto" (mkmmd.solvers.strands_gpu, the
                              same model stepped on the card in 32-bit floats, where mkr-solve is built, a solve past its
                              limits on the CPU; else strands' numba, else numpy), "gpu", "numba" or "numpy"
  gravity = [[t, scale], ...] the world's gravity over time (1 as it is, 0 none: the hair floats; linear between keys,
                              held outside them; the first frame settles under the first key's)
  loop = false                a clip that loops: after the run, the frame before clip time 0 takes the state the last
                              frame left (positions, velocities) and the clip is simulated again from it, so frame 0's
                              hair goes on from the last frame's (pose the body before 0 as at the clip's end)
A member whose [[cast]] says physics = "none" is left out; a table with no keys simulates nothing (the log says so); a table
named after no cast member or holding a key this stage does not read is refused (mkmmd.core.tables).
The whole frame range is simulated (the pre-roll lets the hair settle while the character eases into its pose).

Branching chains (a strand that splits) are decomposed: the trunk follows the deepest subtree, every other subtree
becomes a chain anchored on the bone it grows from. Trunks and plain chains are solved first and keyed; then the
branches are solved riding the keyed trunks, level by level. The bodies of every simulated bone are left out of
the colliders (they move with the hair). Chain bones get LINEAR rotation keys on every frame.

The members' passes of a level are one job: their sources are sampled in one go over the frames, each pass is given
the colliders that come within its reach on some frame (`near`: the solver would never gather the others, so the
result is the one of all of them to the bit, and a change far from a member keeps its solve's cache), and their
solves run side by side (Ctx.solve_all; those on the card in one run of mkr-solve). A member whose sampling reads bones
another member's sim keys (a collider hung on its hair) waits for that member as it did when members ran one after another
(`_rounds`).

Worn props (with or without a [sim.<cast>] table): `simulate_cables` swings their cords (mkmmd.solvers.cable_gpu where
mkr-solve is built, else mkmmd.solvers.cable; solved beside the hair when they read nothing its keys move, else beside
the straps) and `simulate_straps` lets their straps move as bands do (mkmmd.solvers.strap_gpu where mkr-solve is built,
else mkmmd.solvers.strap)."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np

from ... import cache as CA
from ...core import cast as CN
from ...core import families as FAM
from ...core import tables as TB
from ...solvers import card
from ...solvers import geom
from ...solvers import strands as ST
from ...solvers import strands_gpu as GPU
from .. import keys as K
from .. import scope as SCOPE
from ..ops_sample import resolve_collider
from . import BuildError
from . import walkmemo as WM

DEFAULT_FAMILIES = sorted(FAM.HAIR_FAMILIES | {"ears", "tail"})


def _mat(m):
    return np.array([list(r) for r in m], float)


def _quats(R):
    """(F, S, 3, 3) rotations -> (F, S, 4) unit w x y z quaternions, sign-continuous along F."""
    F, S = R.shape[:2]
    q = geom.mat_to_quat(R.reshape(-1, 3, 3)).reshape(F, S, 4)
    for k in range(1, F):
        flip = np.einsum("sj,sj->s", q[k], q[k - 1]) < 0
        q[k, flip] *= -1.0
    return q


def _matmul(A, B):
    """A @ B for (..., 4, 4) float32 arrays as mathutils' Matrix @ Matrix computes it (each float product summed in
    double, rounded to float): the same values to the bit, many at once."""
    P = (A[..., :, :, None] * B[..., None, :, :]).astype(np.float64)
    return (((P[..., 0, :] + P[..., 1, :]) + P[..., 2, :]) + P[..., 3, :]).astype(np.float32)


def sample_sources(sources, frames, memo=None):
    """Posed world frames (unscaled) of shape sources on every frame: positions (F, S, 3), rotations (F, S, 3, 3). Only
    the sources and what they depend on are evaluated (scope.only). A bone's world matrix is its armature's world
    matrix @ its pose matrix, as mathutils makes it (`_matmul`), every bone of an armature read at once. `memo`
    (walkmemo.Memo): each armature's bones and each object read are kept by what they depend on, and those it finds
    are not walked."""
    sc = bpy.context.scene
    F, S = len(frames), len(sources)
    pos, rot = np.zeros((F, S, 3)), np.tile(np.eye(3), (F, S, 1, 1))
    buf = np.tile(np.eye(4), (S, 1, 1))                   # one frame's matrices; the world's stays the identity
    arms = {o.name: o for o in bpy.data.objects if o.type == "ARMATURE"}
    bones = {}                                            # armature -> (columns, its pose bones' indices, a buffer)
    for j, (kind, owner, name) in enumerate(sources):
        if kind == "bone":
            if owner not in bones:
                order = {pb.name: k for k, pb in enumerate(arms[owner].pose.bones)}
                bones[owner] = (order, [], [], np.empty(16 * len(order), np.float32))
            bones[owner][1].append(j)
            bones[owner][2].append(bones[owner][0][name])
    objects = [(j, name) for j, (kind, owner, name) in enumerate(sources) if kind == "object"]
    flist = [int(f) for f in frames]
    raw, keys = {}, {}                                    # ("arm", name) -> {W, P}; ("obj", j) -> {M}
    if memo is not None:
        for owner, (_, cols, at, _) in bones.items():
            k = ("arm", owner)
            keys[k] = memo.key("sim.bones", [arms[owner]], (owner, list(at), flist))
            got = memo.get(keys[k])
            if got is not None:
                raw[k] = got
        for j, name in objects:
            k = ("obj", j)
            keys[k] = memo.key("sim.object", [bpy.data.objects[name]], (name, flist))
            got = memo.get(keys[k])
            if got is not None:
                raw[k] = got
    walk_bones = {o: v for o, v in bones.items() if ("arm", o) not in raw}
    walk_objects = [(j, name) for j, name in objects if ("obj", j) not in raw]
    for owner, (_, _, at, _) in walk_bones.items():
        raw[("arm", owner)] = {"W": np.empty((F, 4, 4), np.float32), "P": np.empty((F, len(at), 4, 4), np.float32)}
    for j, _ in walk_objects:
        raw[("obj", j)] = {"M": np.empty((F, 4, 4))}
    reads = [arms[o] for o in walk_bones] + [bpy.data.objects[name] for _, name in walk_objects]
    if reads:
        with SCOPE.only(reads):
            for i, f in enumerate(frames):
                sc.frame_set(int(f))
                dg = bpy.context.evaluated_depsgraph_get()
                for owner, (_, cols, at, pose) in walk_bones.items():
                    ae = arms[owner].evaluated_get(dg)
                    ae.pose.bones.foreach_get("matrix", pose)    # column by column
                    r = raw[("arm", owner)]
                    r["W"][i] = np.array(ae.matrix_world, np.float32)
                    r["P"][i] = pose.reshape(-1, 4, 4)[at].transpose(0, 2, 1)
                for j, name in walk_objects:
                    raw[("obj", j)]["M"][i] = bpy.data.objects[name].evaluated_get(dg).matrix_world
        if memo is not None:
            for owner in walk_bones:
                memo.put(keys[("arm", owner)], raw[("arm", owner)])
            for j, _ in walk_objects:
                memo.put(keys[("obj", j)], raw[("obj", j)])
    elif len(frames):                                     # where a walk leaves the scene
        sc.frame_set(int(frames[-1]))
    for i in range(F):
        for owner, (_, cols, at, _) in bones.items():
            r = raw[("arm", owner)]
            buf[cols] = _matmul(r["W"][i], r["P"][i])
        for j, _ in objects:
            buf[j] = raw[("obj", j)]["M"][i]
        M = geom.unscaled(buf)
        pos[i], rot[i] = M[:, :3, 3], M[:, :3, :3]
    return pos, rot


def collider_items(ctx, spec, arm, floor):
    specs = []
    cs = spec.get("colliders")
    if isinstance(cs, str):
        sets = ctx.data.get("colliders", {})
        if cs not in sets:
            raise BuildError(f"no collider set {cs!r}")
        specs += list(sets[cs])
    elif cs:
        specs += list(cs)
    if spec.get("props", True):
        for p in ctx.props.values():
            specs += p.colliders
    if spec.get("fingers", True):
        specs += [{"type": "fingers", "armature": c.arm.name, "tag": f"hand:{c.name}"} for c in ctx.cast.values()]
    if floor is not None:
        specs.append({"type": "floor", "z": floor})
    return [it for s in specs for it in resolve_collider(s, arm.name)]


def gravity_scale(keys, ts, where):
    """`gravity = [[t, scale], ...]` (clip seconds; 1 is the world's gravity, 0 none, held before the first key and after
    the last, linear between) as one scale per time of `ts`."""
    try:
        pts = sorted((float(t), float(g)) for t, g in keys)
    except (TypeError, ValueError):
        raise BuildError(f"{where}: gravity is [[t, scale], ...] (clip seconds, 1 = the world's gravity)") from None
    if not pts:
        raise BuildError(f"{where}: gravity has no keys")
    return np.interp(np.asarray(ts, float), [t for t, _ in pts], [g for _, g in pts])


def _keyed_quats(arm, bone, frames):
    """The bone-local rotation (n, 4) w x y z a bone's keys give on `frames` (identity where it has no curve)."""
    act = arm.animation_data.action if arm.animation_data else None
    path = f'pose.bones["{bone}"].rotation_quaternion'
    fcs = [act.fcurves.find(path, index=c) if act else None for c in range(4)]
    q = np.array([[fc.evaluate(f) if fc is not None else float(c == 0) for c, fc in enumerate(fcs)] for f in frames])
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _over(a, b):
    """Quaternion products a[i] * b[i] ((n, 4) w x y z): the rotation b, then a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(1)
    v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])
    return np.c_[w, v]


REACH_SLACK = 0.5            # metres a collider must stay beyond a pass's reach on every frame to be left out of it: the
#                             substeps between frames and a particle overshooting its length within one (`_Pass.near`)


def _bounds(it):
    """A collider item's bounding sphere in its source's frame, as the solver bounds it (strands._NumbaEngine._shapes):
    centre (3,), radius."""
    if it["kind"] == "sphere":
        return np.asarray(it["c"], float), float(it["R"])
    if it["kind"] == "capsule":
        a, b = np.asarray(it["a"], float), np.asarray(it["b"], float)
        return 0.5 * (a + b), float(it["R"]) + 0.5 * float(np.linalg.norm(b - a))
    M = np.asarray(it["M"], float)
    if it["kind"] == "box":
        return M[:3, 3], float(np.linalg.norm(it["half"]))
    return M[:3, 3], float(np.hypot(it["R"], it["hh"]))


class _Pass:
    """One level of one member's chains (`run`): its chains and the sources it may read (its anchors, its model's
    bodies, every collider's source); after the sampling (`take`) the colliders within its reach and the solver's call;
    after the solve (`key`) its bones keyed."""

    def __init__(self, ctx, mem, lv):
        self.ctx, self.mem, self.m, self.spec = ctx, mem, mem["m"], mem["spec"]
        self.rig = dict(mem["m"].rig, chains=mem["levels"][lv], bodies=mem["bodies"])
        self.chains = geom.Chains(self.rig, mem["fams"])
        self.tag = f"{mem['name']}-L{lv}"
        self.items = mem["items"]
        own = self.shapes([])
        self.total = sum(len(v) for v in own.items.values()) + sum(it["kind"] != "floor" for it in self.items)
        self.reads = list(dict.fromkeys(own.sources + [tuple(it["source"]) for it in self.items
                                                       if it["kind"] != "floor"]))

    def shapes(self, items):
        """The solver's shapes with these collider items: the anchors, the model's bodies, the items (strands.main's
        order, so the sources come in the order they did)."""
        arm = self.m.arm.name
        shapes = geom.Shapes()
        for a in sorted(set(self.chains.anchor)):
            shapes.src("bone", arm, a)
        geom.model_shapes(shapes, self.rig, arm, skip_bones=self.chains.chain_bones)
        for it in items:
            shapes.add_item(dict(it))
        return shapes

    def near(self, where, pos, rot):
        """The collider items that come within the solver's reach of the chains on some frame (the floor always). A
        particle stays within its chain's length of the chain's root and the root within its rest distance of its
        anchor; the solver gathers a shape whose bounding sphere comes within SMOOTH log(count + 1) + REACH of a
        segment (count: every shape, `shapes_total`) and tries pushes only nearer than that. So a shape that stays
        farther than that, half the longest segment, the largest particle and REACH_SLACK from every anchor's reach on
        every frame is never gathered: it is left out. Unknown params keep every item (the solver refuses them)."""
        ch, arm, A0 = self.chains, self.m.arm, self.A0
        try:
            pr = ST.resolve_params(sorted(set(ch.family)), self.spec.get("params"))
        except ValueError:
            return list(self.items)
        r_max = max(min(r * pr[f]["radius"], pr[f]["radius_max"]) for r, f in zip(ch.radius, ch.family))
        seg = np.linalg.norm(ch.end - ch.head, axis=1)
        cut = ST.SMOOTH * np.log(self.total + 1.0) + 1e-6 + ST.REACH + 0.5 * seg.max() + r_max + REACH_SLACK
        head = geom.apply(A0, ch.head)
        root = np.arange(len(ch))
        for i in range(len(ch)):                             # parents come before their children
            if ch.parent[i] >= 0:
                root[i] = root[ch.parent[i]]
        anchors = sorted(set(ch.anchor))
        reach = np.zeros(len(anchors))
        for k, a in enumerate(anchors):
            ap = geom.unscaled(A0 @ _mat(arm.data.bones[a].matrix_local))[:3, 3]
            mine = [i for i in range(len(ch)) if ch.anchor[i] == a]
            reach[k] = max(np.linalg.norm(head[root[i]] - ap) + ch.arc[i] for i in mine)
        at = pos[:, [where[("bone", arm.name, a)] for a in anchors]]                  # (F, anchors, 3)
        keep = []
        for it in self.items:
            if it["kind"] != "floor":
                c, rad = _bounds(it)
                j = where[tuple(it["source"])]
                ctr = pos[:, j] + rot[:, j] @ c                                     # (F, 3)
                if (np.linalg.norm(ctr[:, None] - at, axis=2) - reach[None] - rad).min() > cut:
                    continue
            keep.append(it)
        return keep

    def take(self, where, pos, rot):
        """After the sampling (`where`: source -> its column of pos (F, U, 3) and rot (F, U, 3, 3)): the colliders near
        the chains and the solver's call (module, arrays, spec, tag), as this pass alone sampled it."""
        ctx, m, spec, ch, A0 = self.ctx, self.m, self.spec, self.chains, self.A0
        frames, arm = ctx.frames, m.arm
        self.near_items = self.near(where, pos, rot)
        sources = [list(s) for s in self.shapes(self.near_items).sources]
        B = arm.data.bones
        rest_R, rest_p = np.tile(np.eye(3), (len(sources), 1, 1)), np.zeros((len(sources), 3))
        for j, (kind, owner, bone) in enumerate(sources):
            if kind == "bone":
                M = geom.unscaled(A0 @ _mat(bpy.data.objects[owner].data.bones[bone].matrix_local))
                rest_R[j], rest_p[j] = M[:3, :3], M[:3, 3]
        cols = [where[tuple(s)] for s in sources]
        arrays = {"head": geom.apply(A0, ch.head), "end": geom.apply(A0, ch.end),
                  "bone_rest_R": np.array([geom.unscaled(A0 @ _mat(B[b].matrix_local))[:3, :3] for b in ch.bones]),
                  "src_pos": pos[:, cols], "src_quat": _quats(rot[:, cols]), "rest_R": rest_R, "rest_p": rest_p}
        wind = dict(spec.get("wind") or {})
        carrier = wind.pop("carrier", None)
        if carrier:
            veh = getattr(ctx, "vehicles", {}).get(carrier)
            if veh is None:
                raise BuildError(f"sim.{m.name}: wind carrier {carrier!r} is not a vehicle")
            arrays["carrier_vel"] = np.gradient(np.asarray(veh["pos"], float), axis=0) * ctx.fps
        t0 = ctx.time(frames[0])                                     # the solver's clock: seconds from the first frame
        for key in ("speed", "direction"):
            keys = wind.get(key)
            if isinstance(keys, list) and keys and isinstance(keys[0], list):
                try:
                    wind[key] = [[float(k[0]) - t0] + [float(v) for v in k[1:]] for k in keys]
                except (TypeError, ValueError, IndexError):
                    raise BuildError(f"sim.{m.name}.wind.{key}: keys are [[t, ...], ...] on clip seconds") from None
        if spec.get("gravity") is not None:
            arrays["gravity"] = gravity_scale(spec["gravity"], [ctx.time(f) for f in frames], f"sim.{m.name}")
        solver_spec = {"rig": self.rig, "families": self.mem["fams"], "armature": arm.name,
                       "frames": [int(frames[0]), int(frames[-1])], "fps": ctx.fps,
                       "substeps": int(spec.get("substeps", 10)), "settle_s": float(spec.get("settle_s", 1.5)),
                       "sources": sources, "model_bodies": True, "colliders": self.near_items,
                       "shapes_total": self.total, "params": spec.get("params") or {}, "wind": wind or None,
                       "use_masks": bool(spec.get("use_masks", False)),
                       "anchor_free": float(spec.get("anchor_free", geom.ANCHOR_FREE)),
                       "window": [min(ctx.frame0, int(frames[-1]) - 2), int(frames[-1])],   # a still's frame, two before
                       "engine": spec.get("engine", "auto")}
        loop = _loop_frame(ctx, m, spec)
        if loop is not None:
            solver_spec["loop"] = loop
        engine = solver_spec["engine"]
        self.gpu = engine == "gpu" or engine == "auto" and gpu_solver()
        return ("mkmmd.solvers.strands_gpu" if self.gpu else "mkmmd.solvers.strands"), arrays, solver_spec, self.tag

    def key(self, res):
        """Key the solved chain bones, LINEAR on every frame; a twitch keyed on a chain bone rides the sim."""
        arm, frames = self.m.arm, self.ctx.frames
        for i, b in enumerate(self.chains.bones):
            q = res["quats"][:, i]
            if b in self.m.twitched:
                q = _over(q, _keyed_quats(arm, b, frames))
            K.key_bone_quats(arm, b, frames, q, interp="LINEAR")


def _sample(ctx, passes, before=None):
    """Sample the sources every pass may read in one go over the frames (each armature's world matrix on the first
    frame first, which a pass reads its rest frames in) and return (each pass's solver call (`_Pass.take`), the
    samples). `before`: (the samples of the level before, the bones keyed since as (armature, bone) pairs): a source
    sampled there whose `_support` none of those keys move is taken from them, the others are sampled again."""
    frames = ctx.frames
    bpy.context.scene.frame_set(int(frames[0]))
    dg = bpy.context.evaluated_depsgraph_get()
    for p in passes:
        p.A0 = geom.unscaled(_mat(p.m.arm.evaluated_get(dg).matrix_world))
    union = list(dict.fromkeys(s for p in passes for s in p.reads))
    old, keyed = before if before is not None else ({}, set())
    kept = [s for s in union if s in old["where"] and not _support([s]) & keyed] if old else []
    again = set(union) - set(kept)
    fresh = [s for s in union if s in again]
    pos, rot = np.zeros((len(frames), len(union), 3)), np.zeros((len(frames), len(union), 3, 3))
    where = {s: j for j, s in enumerate(union)}
    if kept:
        cols, src = [where[s] for s in kept], [old["where"][s] for s in kept]
        pos[:, cols], rot[:, cols] = old["pos"][:, src], old["rot"][:, src]
    if fresh:
        cols = [where[s] for s in fresh]
        pos[:, cols], rot[:, cols] = sample_sources(fresh, frames, WM.of(ctx))
    return [p.take(where, pos, rot) for p in passes], {"where": where, "pos": pos, "rot": rot}


def _support(sources):
    """The bones, as (armature name, bone name), whose keys move what `sources` read: each bone read and its parents,
    the bone an object hangs from (through the object's parents) and the target bones of their constraints, followed
    through."""
    out = set()

    def bone(arm_name, name):
        arm = bpy.data.objects.get(arm_name)
        b = arm.data.bones.get(name) if arm is not None and arm.type == "ARMATURE" else None
        while b is not None and (arm_name, b.name) not in out:
            out.add((arm_name, b.name))
            pb = arm.pose.bones.get(b.name)
            for c in (pb.constraints if pb is not None else ()):
                targets(c)
            b = b.parent

    def targets(c):
        t, sub = getattr(c, "target", None), getattr(c, "subtarget", "")
        if t is not None and t.type == "ARMATURE" and sub:
            bone(t.name, sub)

    for kind, owner, name in sources:
        if kind == "bone":
            bone(owner, name)
        o = bpy.data.objects.get(name) if kind == "object" else None
        while o is not None:
            if o.parent is not None and o.parent_type == "BONE":
                bone(o.parent.name, o.parent_bone)
            for c in o.constraints:
                targets(c)
            o = o.parent
    return out


def _rounds(ctx, members):
    """The members in rounds, each sampled and solved together. Two members of which one reads what the other's sim
    keys move (`_support`) go one round apart, in the cast's order, as when members ran one after another; the others
    share round 0."""
    keyed = [{(m["m"].arm.name, b) for pieces in m["levels"].values() for c in pieces for b in c["bones"]}
             for m in members]
    reads = [_support(dict.fromkeys(s for lv in m["levels"] for s in _Pass(ctx, m, lv).reads)) for m in members]
    rnd = []
    for i in range(len(members)):
        rnd.append(max([rnd[j] + 1 for j in range(i) if reads[i] & keyed[j] or reads[j] & keyed[i]], default=0))
    return [[m for m, r in zip(members, rnd) if r == k] for k in range(max(rnd, default=-1) + 1)]


def gpu_solver():
    """Whether mkr-solve is built (card.binary): engine "auto" then solves on the card."""
    try:
        card.binary()
    except RuntimeError:
        return False
    return True


def _loop_frame(ctx, m, spec):
    """`loop`: the frame before clip time 0, where the second run starts from the clip's end; None without it."""
    loop = spec.get("loop", False)
    if not isinstance(loop, bool):
        raise BuildError(f"sim.{m.name}.loop: true or false (true: the clip loops, frame 0 goes on from the last frame)")
    if not loop:
        return None
    if ctx.frame0 - 1 < int(ctx.frames[0]):
        raise BuildError(f"sim.{m.name}.loop: the clip needs a pre-roll (a frame before clip time 0 to start the "
                         f"second run on): give [scene] start a frame before [project] frame0")
    return int(ctx.frame0) - 1


def families(ctx, name, m):
    """The chain families the sim moves for cast member `name` (those of its `[sim.<cast>] families`, by default the
    hair families, ears and tail, that its rig.json has): none without a table or with an empty one, with
    `physics = "none"` or without a rig.json."""
    spec = ctx.section("sim", name)
    if not spec or CN.physics(m.spec) == "none" or m.rig is None:
        return []
    have = {c["family"] for c in m.rig["chains"]}
    return [f for f in (spec.get("families") or DEFAULT_FAMILIES) if f in have]


def run(ctx):
    ctx.check_tables("sim")
    out, members = {}, []
    for name, m in ctx.cast.items():
        spec = ctx.section("sim", name)
        if not spec:
            if name in ctx.section("sim"):
                ctx.log("WARNING", f"sim.{name}: the table is empty, so nothing is simulated (give it keys, or remove it)")
            continue
        if CN.physics(m.spec) == "none":
            out[name] = {"skipped": "physics = \"none\""}
            ctx.log(f"sim {name}: skipped, [[cast]] physics = \"none\" gives the member no secondary motion")
            continue
        if m.rig is None:
            raise BuildError(f"sim.{name}: the cast member has no rig.json (register it with mk assets add)")
        rig = m.rig
        fams = families(ctx, name, m)
        if not fams:
            ctx.log(f"sim {name}: no chains in families {spec.get('families') or DEFAULT_FAMILIES}")
            continue
        levels = {}
        for lv, piece in geom.split_chains(rig, fams):
            levels.setdefault(lv, []).append(piece)
        simulated = {b for pieces in levels.values() for p in pieces for b in p["bones"]}
        bodies = [b for b in rig["bodies"] if b.get("bone") not in simulated]
        try:
            floor = TB.floor_z(spec.get("floor", True), f"[sim.{name}] floor")
        except TB.TableError as e:
            raise BuildError(str(e)) from None
        if len(members) == 1:            # the members after the first resolved their colliders (an object's scale and
            bpy.context.scene.frame_set(int(ctx.frames[-1]))    # bounds) on the last frame, where sampling left the scene
        items = collider_items(ctx, spec, m.arm, floor)
        out[name] = info = {"families": fams, "colliders": len(items), "floor_z": floor, "passes": [], "bones": 0}
        members.append({"name": name, "m": m, "spec": spec, "fams": fams, "levels": levels, "bodies": bodies,
                        "items": items, "info": info, "pen": 0.0})
    cords = cable_jobs(ctx)
    solving = _cables_beside_hair(ctx, cords, members)
    k0 = ctx.frame0 - int(ctx.frames[0])
    for group in _rounds(ctx, members):
        samples, keyed = None, set()                    # a later level samples again only what the keys since moved
        for lv in sorted({lv for mem in group for lv in mem["levels"]}):
            passes = [_Pass(ctx, mem, lv) for mem in group if lv in mem["levels"]]
            calls, samples = _sample(ctx, passes, None if samples is None else (samples, keyed))
            for p, (res, rep) in zip(passes, ctx.solve_all(calls)):
                if p.gpu and rep.get("engine") != "gpu":
                    most = ", ".join(f"{n} {what}" for what, n in GPU.LIMITS.items())
                    ctx.log(f"sim {p.tag}: past the GPU solver's limits ({most} a solve), solved on the CPU "
                            f"({rep.get('engine')})")
                p.key(res)
                keyed.update((p.m.arm.name, b) for b in p.chains.bones)
                mem = p.mem
                mem["pen"] = max(mem["pen"], float(res["pen"][k0:, 0].max()))
                mem["info"]["passes"].append({"level": lv, "chains": len(mem["levels"][lv]), "bones": len(p.chains),
                                              "near": len(p.near_items), "engine": rep.get("engine"),
                                              "seconds": (rep.get("seconds") or {}).get("total"),
                                              "report": rep.get("report"),
                                              **({"loop": rep["loop"]} if rep.get("loop") else {})})
                mem["info"]["bones"] += len(p.chains)
    for mem in members:
        info = mem["info"]
        info["penetration_mm_max"] = round(mem["pen"] * 1000, 2)
        ctx.log("sim", mem["name"], json.dumps({k: v for k, v in info.items() if k != "passes"}, ensure_ascii=False),
                [(p["level"], p["chains"], p["bones"], p["near"], p["seconds"]) for p in info["passes"]])
    if cords and solving is None:
        solving = cable_solves(ctx, cords)             # the straps are sampled and solved meanwhile
    straps = simulate_straps(ctx)
    if cords:
        out["cables"] = simulate_cables(ctx, cords, solving)
    if straps:
        out["straps"] = straps
    return out


CABLE_SUBSTEPS = 8
CABLE_SETTLE_S = 2.0
CABLE_STEPS = 3               # curve steps between two particles (3 cm apart): 1 cm; the hung curve's 12 were 2.5 mm, and a
#                               3.4 m lead too many vertices to bake on every frame


def cable_jobs(ctx):
    """The cord of every worn prop whose wear `cable` has not `sim = false` (docs/design.md: Playing a worn guitar):
    [(prop name, its curve, the hung shape, the sources its solve reads, its spec)]."""
    jobs = []
    skip_fams = FAM.HAIR_FAMILIES | {"ears", "tail"}
    for pname, prop in ctx.props.items():
        worn = getattr(prop, "worn", None)
        cs = (worn or {}).get("cable")
        if not cs or not cs.get("sim", True):
            continue
        m = ctx.cast[worn["cast"]]
        anchors = {a["name"]: a for a in prop.card.get("use", {}).get("anchor", [])}
        a = anchors.get(cs.get("anchor", "jack"))
        obj = bpy.data.objects.get(cs.get("object", f"{pname}_cable"))
        if a is None or obj is None or obj.type != "CURVE" or not obj.data.splines:
            raise BuildError(f"prop {pname!r}: the cable to swing is missing (its anchor or its curve; the pose stage "
                             f"hangs it)")
        shape = np.array([tuple(p.co)[:3] for p in obj.data.splines[0].points], float)
        hair = {b for c in (m.rig or {}).get("chains", []) if c["family"] in skip_fams for b in c["bones"]}
        bodies = [b for b in (m.rig or {}).get("bodies", []) if b.get("bone") and b["bone"] not in hair and "geom" in b]
        shapes = geom.Shapes()
        plug = shapes.src("object", "", a["object"])
        dsrc = shapes.src("object", "", prop.root.name)
        geom.model_shapes(shapes, {"bodies": bodies}, m.arm.name)
        spec = {"sources": [list(s) for s in shapes.sources], "plug": plug, "dir_src": dsrc,
                "dir": [float(v) for v in a.get("dir", (0.0, 0.0, -1.0))], "bodies": bodies, "armature": m.arm.name,
                "floor_z": float(worn["floor_z"]), "radius": float(cs.get("radius", 0.0032)),
                "fps": ctx.fps, "substeps": CABLE_SUBSTEPS, "settle_s": CABLE_SETTLE_S}
        jobs.append((pname, obj, shape, list(shapes.sources), spec))
    return jobs


def _cable_calls(ctx, jobs):
    """Every cord's solve (Ctx.solve_all's calls), its sources sampled in one pass over the frames: on the card where
    mkr-solve is built (as the hair's engine "auto")."""
    pos, rot = sample_sources([s for job in jobs for s in job[3]], ctx.frames, WM.of(ctx))
    module = "mkmmd.solvers.cable_gpu" if gpu_solver() else "mkmmd.solvers.cable"
    calls, at = [], 0
    for pname, obj, shape, sources, spec in jobs:            # each cord's columns, as its own pass gave them
        p, r = (np.ascontiguousarray(x[:, at:at + len(sources)]) for x in (pos, rot))
        at += len(sources)
        calls.append((module, {"shape": shape, "src_pos": p, "src_quat": _quats(r)}, spec, f"cable-{pname}"))
    return calls


def cable_solves(ctx, jobs):
    """Sample the cords' sources and start their solves (Ctx.solve_all) on a thread: a future of its results."""
    calls = _cable_calls(ctx, jobs)
    pool = ThreadPoolExecutor(1)
    solving = pool.submit(ctx.solve_all, calls)
    pool.shutdown(wait=False)
    return solving


def _cables_beside_hair(ctx, jobs, members):
    """The cords' solves started before the hair's (cable_solves), when nothing they read (`_support`) moves with a bone
    the hair keys: the hair's first sampling hides them, and the card takes the two runs in turn. None when they must
    wait for the hair's keys (a body on a simulated skirt bone), said in the log."""
    if not jobs:
        return None
    keyed = {(m["m"].arm.name, b) for m in members for pieces in m["levels"].values() for c in pieces
             for b in c["bones"]}
    hit = _support([s for job in jobs for s in job[3]]) & keyed
    if hit:
        ctx.log(f"cables: solved after the hair: they read {len(hit)} bones it keys "
                f"({', '.join(f'{a}:{b}' for a, b in sorted(hit)[:3])}{' ...' if len(hit) > 3 else ''})")
        return None
    return cable_solves(ctx, jobs)


def simulate_cables(ctx, jobs, solving):
    """Swing the cords `jobs` (cable_jobs) with mkmmd.solvers.cable_gpu or mkmmd.solvers.cable, their solves `solving`
    (cable_solves): from the hung shape (the pose stage's), the plug follows the jack on every frame and the cord falls
    against the wearer's collision bodies (all but the hair's, ears' and tail's) and the floor it was hung on (the
    wearer's root at the settled base pose: keys may lift her off it). The curve gets a control point every few
    centimetres, keyed on every frame (LINEAR), in place of the hook that only dragged its top. Every cord's sources are
    sampled in one pass over the frames and the cords are solved side by side."""
    out = {}
    results = solving.result()
    gpu = gpu_solver()
    for (pname, obj, *_), (res, rep) in zip(jobs, results):
        if gpu and rep.get("engine") != "gpu":
            ctx.log(f"cable {pname}: solved on the CPU ({rep.get('engine')}): past the GPU solver's limits or the "
                    f"card failed (the solve's log says which)")
        x = np.asarray(res["x"], float)
        cu = obj.data
        cu.splines.clear()
        sp = cu.splines.new("NURBS")
        sp.points.add(x.shape[1] - 1)
        sp.order_u, sp.use_endpoint_u = 4, True
        cu.resolution_u = CABLE_STEPS
        k0 = ctx.frame0 - int(ctx.frames[0])
        for pt, p in zip(sp.points, x[k0]):
            pt.co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
        for md in [md for md in obj.modifiers if md.type == "HOOK"]:
            obj.modifiers.remove(md)
        for i in range(x.shape[1]):
            for k in range(3):
                K.set_fcurve(cu, f"splines[0].points[{i}].co", k, ctx.frames, x[:, i, k], interp="LINEAR")
        out[pname] = rep
        ctx.log("cable", pname, json.dumps(rep))
    return out


STRAP_SUBSTEPS = 8
STRAP_SETTLE_S = 1.0


def _skinned_points(arm, points, bones, weights):
    """A helper mesh of loose points (the armature's rest frame) skinned to `arm` with `weights` (n, len(bones)):
    evaluated on a frame, it is where her skin takes each point. The caller removes it."""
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


def simulate_straps(ctx):
    """Let the strap of every worn prop whose wear `strap` has not `sim = false` move as a band does (docs/design.md:
    Playing a worn guitar) with mkmmd.solvers.strap_gpu where mkr-solve is built (as the hair's engine "auto"), else
    mkmmd.solvers.strap: where it lies on its wearer her skin carries it (a helper mesh skinned like her says where, on
    every frame), at the buttons the prop holds it, and the runs between hang with the strap's `slack`, swing and settle.
    The band's mesh is then played from a point cache beside the scene (<blend>.wear/<strap>.pc2, a Mesh Cache
    modifier), in place of the one stiff shape that rode the prop. Every strap is sampled in one pass over the frames
    and the straps are solved side by side (on the card in one run)."""
    from . import cloth as CLOTH
    from . import wear as WEAR
    out, jobs = {}, []
    sc = bpy.context.scene
    F = len(ctx.frames)
    try:
        for pname, prop in ctx.props.items():
            st = (getattr(prop, "worn", None) or {}).get("strap")
            if not st or not st["sim"]:
                continue
            m = ctx.cast[prop.worn["cast"]]
            path, normals = st["path"], st["normals"]
            real = np.isfinite(st["under"]).all(1)
            probe = _skinned_points(m.arm, np.vstack([path, path + 0.02 * normals,
                                                      np.where(real[:, None], st["under"], path)]),
                                    st["bones"], np.tile(st["weights"], (3, 1)))
            jobs.append({"pname": pname, "prop": prop, "m": m, "st": st, "obj": bpy.data.objects[st["object"]],
                         "n": len(path), "real": real, "probe": probe, "skinned": np.zeros((F, 3 * len(path), 3)),
                         "W": np.zeros((F, 4, 4)), "co": np.empty(9 * len(path))})
        if not jobs:
            return out
        bpy.context.view_layer.update()
        with SCOPE.only([x for j in jobs for x in (j["m"].arm, j["prop"].root, j["obj"], j["probe"])]):
            for i, f in enumerate(ctx.frames):
                sc.frame_set(int(f))
                dg = bpy.context.evaluated_depsgraph_get()
                for j in jobs:
                    pe = j["probe"].evaluated_get(dg)
                    pe.to_mesh().vertices.foreach_get("co", j["co"])
                    pe.to_mesh_clear()
                    M = np.array(pe.matrix_world)
                    j["skinned"][i] = j["co"].reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                    j["W"][i] = np.array(j["obj"].evaluated_get(dg).matrix_world)
    finally:
        for j in jobs:
            me = j["probe"].data
            bpy.data.objects.remove(j["probe"])
            bpy.data.meshes.remove(me)
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)   # noqa: E731
    gpu = gpu_solver()
    module, calls = "mkmmd.solvers.strap_gpu" if gpu else "mkmmd.solvers.strap", []
    for j in jobs:
        st, n, W, skinned = j["st"], j["n"], j["W"], j["skinned"]
        T = j["prop"].worn["T"]                                  # the band as built: in the prop's frame (T is orthonormal)
        own, own_n = (st["path"] - T[:3, 3]) @ T[:3, :3], st["normals"] @ T[:3, :3]
        under = skinned[:, 2 * n:].copy()
        under[:, ~j["real"]] = np.nan
        calls.append((module,
                      {"rest": st["path"], "kind": st["kind"],
                       "held": np.einsum("fij,nj->fni", W[:, :3, :3], own) + W[:, None, :3, 3],
                       "held_n": unit(np.einsum("fij,nj->fni", W[:, :3, :3], own_n)),
                       "carried": skinned[:, :n], "carried_n": unit(skinned[:, n:2 * n] - skinned[:, :n]),
                       "under": under},
                      {"fps": ctx.fps, "substeps": STRAP_SUBSTEPS, "slack": st["slack"], "standoff": st["standoff"],
                       "settle_s": STRAP_SETTLE_S}, f"strap-{j['pname']}"))
    for j, (res, rep) in zip(jobs, ctx.solve_all(calls)):
        if gpu and rep.get("engine") != "gpu":
            ctx.log(f"strap {j['pname']}: solved on the CPU ({rep.get('engine')}): past the GPU solver's limits or the "
                    f"card failed (the solve's log says which)")
        st, obj, W = j["st"], j["obj"], j["W"]
        Wi = np.linalg.inv(W)                                    # the band on every frame, in the strap object's frame
        x = np.einsum("fij,fnj->fni", Wi[:, :3, :3], np.asarray(res["x"], float)) + Wi[:, None, :3, 3]
        nr = np.einsum("fij,fnj->fni", Wi[:, :3, :3], np.asarray(res["n"], float))
        side = os.path.splitext(ctx.path(ctx.out))[0] + ".wear" if ctx.out else os.path.join(ctx.cache, "strap")
        os.makedirs(side, exist_ok=True)
        pc2 = os.path.join(side, f"{obj.name}.pc2")
        key = hashlib.sha256(np.ascontiguousarray(x).tobytes() + np.ascontiguousarray(nr).tobytes() + json.dumps(
            [st["width"], st["thick"], len(obj.data.vertices), CA.code(WEAR, "band_mesh")]).encode()).hexdigest()
        if not _band_kept(pc2, key, F, len(obj.data.vertices)):
            X = np.stack([WEAR.band_mesh(x[i], nr[i], st["width"], st["thick"]).V for i in range(F)])
            if X.shape[1] != len(obj.data.vertices):
                raise BuildError(f"prop {j['pname']!r}: the strap's mesh has {len(obj.data.vertices)} points, its "
                                 f"frames {X.shape[1]}")
            if os.path.exists(pc2 + ".key"):
                os.unlink(pc2 + ".key")
            CLOTH.write_pc2(pc2, X)
            with open(pc2 + ".key", "w", encoding="utf-8") as fh:
                fh.write(key)
        mc = obj.modifiers.new("frames", "MESH_CACHE")
        mc.cache_format, mc.filepath, mc.frame_start = "PC2", pc2, float(ctx.frames[0])
        out[j["pname"]] = rep
        ctx.log("strap", j["pname"], json.dumps(rep))
    return out


def _band_kept(pc2, key, frames, points):
    """Whether the point cache `pc2` already holds the band made from the inputs `key` hashes (its `.key` file, written
    after it): `frames` frames of `points` points. A strap whose solve and wearer did not move since the last build
    keeps its frames."""
    try:
        with open(pc2 + ".key", encoding="utf-8") as fh:
            kept = fh.read()
        return kept == key and os.path.getsize(pc2) == 32 + 12 * frames * points
    except OSError:
        return False
