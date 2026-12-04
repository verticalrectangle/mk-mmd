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
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ... import cache as CA
from ... import scn
from ...core import cast as CN
from ...core import exact as EX
from ...core import families as FAM
from ...core import tables as TB
from ...scn import Request, xf
from ...solvers import card
from ...solvers import geom
from ...solvers import strands as ST
from ...solvers import strands_gpu as GPU
from .. import keys as K
from ..scene_shapes import resolve_collider
from . import BuildError

DEFAULT_FAMILIES = sorted(FAM.HAIR_FAMILIES | {"ears", "tail"})


def _mat(m):
    return np.array([list(r) for r in m], float)


def _quats(R):
    """(F, S, 3, 3) rotations -> (F, S, 4) unit w x y z quaternions, sign-continuous along F (`_continuous`)."""
    F, S = R.shape[:2]
    return _continuous(geom.mat_to_quat(R.reshape(-1, 3, 3)).reshape(F, S, 4))


def _continuous(q):
    """(F, S, 4) quaternions made sign-continuous along F in place, column by column as K.continuous makes one: each
    frame's turned to the side of the one before (its sign flips where the dot of the two is negative, and starts
    again where it is neither negative nor positive). Returns `q`."""
    if len(q) > 1:
        d = np.einsum("fsj,fsj->fs", q[1:], q[:-1])
        neg = np.concatenate([np.zeros((1, q.shape[1]), np.int64), np.cumsum(d < 0, axis=0)])
        reset = np.concatenate([np.ones((1, q.shape[1]), bool), ~((d < 0) | (d > 0))])
        base = np.maximum.accumulate(np.where(reset, neg, 0), axis=0)
        q[(neg - base) % 2 == 1] *= -1.0
    return q


def sample_sources(sources, frames, memo=None, out=None):
    """Posed world frames (unscaled) of shape sources on every frame: positions (F, S, 3), rotations (F, S, 3, 3), in
    one `sample` of the scene (mkmmd.scn.current()) that leaves it as the walk leaves it, on the last frame
    (`_request`, `_take`). `memo`: the walk's name for the backend's memo. Nothing is walked when no source is a bone
    or an object (the scene goes to the last frame). `out`: (pos (F, U, 3), rot (F, U, 3, 3), the column of each
    source) written in place and returned, in place of new arrays."""
    sc = scn.current()
    F, S = len(frames), len(sources)
    pos, rot, at = (np.zeros((F, S, 3)), np.empty((F, S, 3, 3)), list(range(S))) if out is None else out
    req = _request(sources, Request())
    if not req:
        _take(sc, None, sources, pos, rot, at)
        if F:                                             # where a walk leaves the scene
            sc.goto(int(frames[-1]))
        return pos, rot
    _take(sc, sc.sample(req, frames, memo=memo, then="last"), sources, pos, rot, at)   # left as the walk leaves it
    return pos, rot


def _request(sources, req):
    """`req` asking what `sample_sources` reads of `sources`."""
    for kind, owner, name in sources:
        if kind == "bone":
            req.world(owner).bones(owner, [name], matrix=True)
        elif kind == "object":
            req.world(name)
    return req


def _take(sc, got, sources, pos, rot, at):
    """`sample_sources`' frames of `sources` from the walk `got` (asked by `_request`) into the columns `at` of `pos`
    and `rot`: a bone's world matrix is its armature's world matrix @ its pose matrix, as mathutils makes it
    (xf.matmul), every bone of an armature at once (`sc.ext("sim").world_frames`); the world's the identity."""
    cols, objs = {}, []
    for j, (kind, owner, name) in enumerate(sources):
        if kind == "bone":
            js, names = cols.setdefault(owner, ([], []))
            js.append(at[j])
            names.append(name)
        elif kind == "object":
            objs.append(j)
        else:
            pos[:, at[j]], rot[:, at[j]] = 0.0, np.eye(3)
    ext = sc.ext("sim")
    if objs:                                              # geom.unscaled's columns, the 3x3 part alone
        ext.world_frames(sc, np.stack([got.matrix_world(sources[j][2]) for j in objs], 1), None, range(len(objs)),
                         [at[j] for j in objs], pos, rot)
    for owner, (js, names) in cols.items():
        bs = got.bones(owner)
        ext.world_frames(sc, bs.matrix, got.matrix_world(owner), [bs.index(n) for n in names], js, pos, rot)


def world_frames(mats, world, pick, cols, pos, rot):
    """`sc.ext("sim").world_frames`' numbers (Blender's backend's): of `mats` (F, B, 4, 4) the matrices `pick`, each
    after `world` (F, 4, 4), the armature's world matrix, as mathutils multiplies (`xf.matmul`; None: as they are);
    the translation into `pos[:, cols]` (F, S, 3) and the 3x3 part with each column divided by its length (at least
    1e-12, `geom.unscaled`'s) into `rot[:, cols]` (F, S, 3, 3), both float64, in place."""
    M = np.asarray(mats)[:, list(pick)]
    if world is not None:
        M = xf.matmul(np.asarray(world)[:, None], M)
    R = np.asarray(M[..., :3, :3], float)
    cols = list(cols)
    pos[:, cols], rot[:, cols] = M[..., :3, 3], R / np.maximum(np.linalg.norm(R, axis=-2, keepdims=True), 1e-12)


def far_items(pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut):
    """`sc.ext("sim").far`'s answer (Blender's backend's), NEAR_CHUNK items at once: item i, the point `points[i]` in
    the frame of column `cols[i]` of `pos` (F, U, 3) and `rot` (F, U, 3, 3) with bounding radius `rad[i]`, is far for
    sure when its least distance from `mid` (F, 3) less `span` (F,) clears `sure_cut`, else when on every frame its
    distance from each anchor `at` (F, A, 3) less the anchor's `reach` (A,) and its radius clears `cut`. (n,) bool."""
    out = np.zeros(len(cols), bool)
    for s in range(0, len(cols), NEAR_CHUNK):
        js, r = list(cols[s:s + NEAR_CHUNK]), rad[s:s + NEAR_CHUNK]
        ctr = pos[:, js] + EX.mv(rot[:, js], points[s:s + NEAR_CHUNK][None])       # (F, k, 3)
        d = ctr - mid[:, None]
        low = (np.sqrt(np.einsum("fki,fki->fk", d, d)) - span[:, None]).min(0) - r
        sure = low > sure_cut                            # beyond the rounding of either form: the exact test agrees
        out[s:s + NEAR_CHUNK] = sure
        test = np.flatnonzero(~sure)
        if len(test):
            gap = np.linalg.norm(ctr[:, test, None] - at[:, None], axis=3) - reach[None, None] - r[test][None, :, None]
            out[s + test] = gap.min(axis=(0, 2)) > cut
    return out


def collider_items(ctx, spec, arm, floor, memo=None):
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
    return [it for s in specs for it in resolve_collider(s, arm.name, memo=memo)]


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


def _keyed_quats(sc, arm, bone, frames):
    """The bone-local rotation (n, 4) w x y z a bone's keys give on `frames` (identity where it has no curve)."""
    path = f'pose.bones["{bone}"].rotation_quaternion'
    q = np.empty((len(frames), 4))
    for c in range(4):
        v = sc.curve(arm, path, c, frames)
        q[:, c] = float(c == 0) if v is None else v
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _over(a, b):
    """Quaternion products a[i] * b[i] ((n, 4) w x y z): the rotation b, then a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(1)
    v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])
    return np.c_[w, v]


REACH_SLACK = 0.5            # metres a collider must stay beyond a pass's reach on every frame to be left out of it: the
#                             substeps between frames and a particle overshooting its length within one (`_Pass.near`)
NEAR_CHUNK = 64              # collider items whose centres `_Pass.near` takes over all frames at once
NEAR_MARGIN = 1e-6           # m: `_Pass.near` leaves an item out on its bound alone when that clears the cut by this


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

    def near(self, where, pos, rot, local):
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
            ap = geom.unscaled(EX.mm(A0, local(arm.name, a)))[:3, 3]
            mine = [i for i in range(len(ch)) if ch.anchor[i] == a]
            reach[k] = max(np.linalg.norm(head[root[i]] - ap) + ch.arc[i] for i in mine)
        at = pos[:, [where[("bone", arm.name, a)] for a in anchors]]                  # (F, anchors, 3)
        mid = at.mean(1)                                     # a sphere round every anchor's reach on each frame: an item
        span = (np.linalg.norm(at - mid[:, None], axis=2) + reach[None]).max(1)       # farther than it is far for sure
        solid = [k for k, it in enumerate(self.items) if it["kind"] != "floor"]
        cr = [_bounds(self.items[k]) for k in solid]
        js = [where[tuple(self.items[k]["source"])] for k in solid]
        sure = self.ctx.sc.ext("sim").far(self.ctx.sc, pos, rot, js, np.array([c for c, _ in cr], float).reshape(-1, 3),
                                          np.array([r for _, r in cr], float), mid, span, at, reach, cut,
                                          cut + NEAR_MARGIN)
        far = {k for k, f in zip(solid, sure) if f}
        return [it for k, it in enumerate(self.items) if k not in far]

    def take(self, where, pos, rot, quats, local):
        """After the sampling (`where`: source -> its column of pos (F, U, 3) and rot (F, U, 3, 3)): the colliders near
        the chains and the solver's call (module, arrays, spec, tag), as this pass alone sampled it."""
        ctx, m, spec, ch, A0 = self.ctx, self.m, self.spec, self.chains, self.A0
        frames, arm = ctx.frames, m.arm
        self.near_items = self.near(where, pos, rot, local)
        sources = [list(s) for s in self.shapes(self.near_items).sources]
        rest_R, rest_p = np.tile(np.eye(3), (len(sources), 1, 1)), np.zeros((len(sources), 3))
        for j, (kind, owner, bone) in enumerate(sources):
            if kind == "bone":
                M = geom.unscaled(EX.mm(A0, local(owner, bone)))
                rest_R[j], rest_p[j] = M[:3, :3], M[:3, 3]
        cols = [where[tuple(s)] for s in sources]
        arrays = {"head": geom.apply(A0, ch.head), "end": geom.apply(A0, ch.end),
                  "bone_rest_R": np.array([geom.unscaled(EX.mm(A0, local(arm.name, b)))[:3, :3] for b in ch.bones]),
                  "src_pos": pos[:, cols], "src_quat": quats(cols),
                  "rest_R": rest_R, "rest_p": rest_p}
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
                       # the clip: a still's frame and the two before it; from the scene's first frame when
                       # `[scene] start` is after frame0
                       "window": [max(int(frames[0]), min(ctx.frame0, int(frames[-1]) - 2)), int(frames[-1])],
                       "engine": spec.get("engine", "auto")}
        loop = _loop_frame(ctx, m, spec)
        if loop is not None:
            solver_spec["loop"] = loop
        engine = solver_spec["engine"]
        self.gpu = engine == "gpu" or engine == "auto" and gpu_solver()
        return ("mkmmd.solvers.strands_gpu" if self.gpu else "mkmmd.solvers.strands"), arrays, solver_spec, self.tag

    def key(self, res):
        """The writes keying the solved chain bones, LINEAR on every frame (`sc.key_many`'s: the curves
        K.key_bone_quats writes, bone by bone, in its order); a twitch keyed on a chain bone rides the sim. A bone not
        in QUATERNION mode is put in it (written only then: a write is a change to the scene)."""
        sc, arm, frames = self.ctx.sc, self.m.arm, self.ctx.frames
        Q = np.array(res["quats"], float)
        pbs = arm.pose.bones
        for i, b in enumerate(self.chains.bones):
            if b in self.m.twitched:
                Q[:, i] = _over(Q[:, i], _keyed_quats(sc, arm, b, frames))
            pb = pbs[b]
            if pb.rotation_mode != "QUATERNION":
                pb.rotation_mode = "QUATERNION"
        _continuous(Q)
        return [(arm, f'pose.bones["{b}"].rotation_quaternion', c, frames, Q[:, i, c],
                 {"interp": "LINEAR", "replace": True, "group": b}) for i, b in enumerate(self.chains.bones)
                for c in range(4)]


def _sample(ctx, passes, before=None, support=None, extra=()):
    """Sample the sources every pass may read in one go over the frames (each armature's world matrix on the first
    frame first, which a pass reads its rest frames in: the scene goes there) and return (each pass's solver call
    (`_Pass.take`), the samples). `before`: (the samples of the level before, the bones keyed since as (armature, bone)
    pairs): a source sampled there whose `_support` none of those keys move is taken from them, the others are sampled
    again. `extra`: more sources read in the same walk (the cords' beside the hair), in the samples' columns."""
    frames = ctx.frames
    ctx.sc.goto(int(frames[0]))
    for p in passes:
        p.A0 = geom.unscaled(_mat(ctx.sc.world(p.m.arm)))
    union = list(dict.fromkeys([s for p in passes for s in p.reads] + [tuple(s) for s in extra]))
    old, keyed = before if before is not None else ({}, set())
    kept = [s for s in union if s in old["where"] and not _support([s], support) & keyed] if old else []
    again = set(union) - set(kept)
    fresh = [s for s in union if s in again]
    pos, rot = np.zeros((len(frames), len(union), 3)), np.zeros((len(frames), len(union), 3, 3))
    where = {s: j for j, s in enumerate(union)}
    if kept:
        cols, src = [where[s] for s in kept], [old["where"][s] for s in kept]
        pos[:, cols], rot[:, cols] = old["pos"][:, src], old["rot"][:, src]
    if fresh:
        sample_sources(fresh, frames, "sim", out=(pos, rot, [where[s] for s in fresh]))
    got = {where[s]: old["quats"][s] for s in kept if s in old["quats"]} if kept else {}   # column -> its quaternions
#                                                  (_quats is column by column: a source kept keeps them)
    rest = old["rest"] if old else {}              # (armature, bone) -> its rest matrix (matrix_local)

    def local(owner, bone):
        if (owner, bone) not in rest:
            rest[owner, bone] = _mat(ctx.sc.objects[owner].data.bones[bone].matrix_local)
        return rest[owner, bone]

    def quats(cols):
        new = list(dict.fromkeys(c for c in cols if c not in got))
        if new:
            got.update(zip(new, ctx.sc.ext("sim").quats(ctx.sc, rot, new)))
        return np.stack([got[c] for c in cols], 1)
    calls = [p.take(where, pos, rot, quats, local) for p in passes]
    return calls, {"where": where, "pos": pos, "rot": rot, "rest": rest,
                   "quats": {s: got[j] for s, j in where.items() if j in got}}


class _Cycle(Exception):
    """A bone's support reaches the bone again (constraints targeting each other): walked without the memo."""


def _support(sources, memo=None):
    """The bones, as (armature name, bone name), whose keys move what `sources` read: each bone read and its parents,
    the bone an object hangs from (through the object's parents) and the target bones of their constraints, followed
    through. `memo`: a dict kept by the caller over calls on the same scene (each source's and bone's support)."""
    memo = {} if memo is None else memo
    out = set()
    for s in sources:
        if s not in memo:
            try:
                memo[s] = _source_support(s, memo)
            except _Cycle:
                for k in [k for k, v in memo.items() if v is None]:
                    del memo[k]
                memo[s] = frozenset(_walk_support([s]))
        out |= memo[s]
    return out


def _source_support(source, memo):
    """`_support` of one source, from the support of each bone it reaches (kept in `memo` by ("bone", arm, name))."""
    objects = scn.current().objects

    def bone(arm_name, name):
        key = ("bone", arm_name, name)
        if key in memo:
            if memo[key] is None:
                raise _Cycle
            return memo[key]
        memo[key] = None
        arm = objects.get(arm_name)
        b = arm.data.bones.get(name) if arm is not None and arm.type == "ARMATURE" else None
        got = set()
        if b is not None:
            got.add((arm_name, b.name))
            pb = arm.pose.bones.get(b.name)
            for c in (pb.constraints if pb is not None else ()):
                got |= targets(c)
            if b.parent is not None:
                got |= bone(arm_name, b.parent.name)
        memo[key] = frozenset(got)
        return memo[key]

    def targets(c):
        t, sub = getattr(c, "target", None), getattr(c, "subtarget", "")
        return bone(t.name, sub) if t is not None and t.type == "ARMATURE" and sub else frozenset()

    kind, owner, name = source
    out = set(bone(owner, name)) if kind == "bone" else set()
    o = objects.get(name) if kind == "object" else None
    while o is not None:
        if o.parent is not None and o.parent_type == "BONE":
            out |= bone(o.parent.name, o.parent_bone)
        for c in o.constraints:
            out |= targets(c)
        o = o.parent
    return frozenset(out)


def _walk_support(sources):
    """`_support` without a memo: the bones walked once each (constraint cycles end where a bone was seen)."""
    out = set()
    objects = scn.current().objects

    def bone(arm_name, name):
        arm = objects.get(arm_name)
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
        o = objects.get(name) if kind == "object" else None
        while o is not None:
            if o.parent is not None and o.parent_type == "BONE":
                bone(o.parent.name, o.parent_bone)
            for c in o.constraints:
                targets(c)
            o = o.parent
    return out


def _rounds(ctx, members, support=None):
    """The members in rounds, each sampled and solved together. Two members of which one reads what the other's sim
    keys move (`_support`) go one round apart, in the cast's order, as when members ran one after another; the others
    share round 0."""
    keyed = [{(m["m"].arm.name, b) for pieces in m["levels"].values() for c in pieces for b in c["bones"]}
             for m in members]
    reads = [_support(dict.fromkeys(s for lv in m["levels"] for s in _Pass(ctx, m, lv).reads), support)
             for m in members]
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
    out, members, seen = {}, [], {}             # seen: the colliders' objects read where the scene stands (resolve_collider)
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
            ctx.sc.goto(int(ctx.frames[-1]))                # bounds) on the last frame, where sampling left the scene
            seen = {}
        items = collider_items(ctx, spec, m.arm, floor, seen)
        out[name] = info = {"families": fams, "colliders": len(items), "floor_z": floor, "passes": [], "bones": 0}
        members.append({"name": name, "m": m, "spec": spec, "fams": fams, "levels": levels, "bodies": bodies,
                        "items": items, "info": info, "pen": 0.0})
    cords = cable_jobs(ctx)
    beside, solving = _cables_beside_hair(ctx, cords, members), None
    k0 = ctx.frame0 - int(ctx.frames[0])
    support, solves = {}, []                       # _support's memo: the scene's parents and constraints stay as they are
    for group in _rounds(ctx, members, support):
        samples, keyed = None, set()                    # a later level samples again only what the keys since moved
        for lv in sorted({lv for mem in group for lv in mem["levels"]}):
            passes = [_Pass(ctx, mem, lv) for mem in group if lv in mem["levels"]]
            extra = [s for job in cords for s in job[3]] if beside and solving is None else []
            calls, samples = _sample(ctx, passes, None if samples is None else (samples, keyed), support, extra)
            if extra:                                   # the cords read in the hair's first walk, solved meanwhile
                solving = cable_solves(ctx, cords, (samples["pos"], samples["rot"],
                                                    [samples["where"][tuple(s)] for s in extra]))
            writes = []                                 # every pass's keys in one write (the passes key apart bones)
            for p, (res, rep) in zip(passes, ctx.solve_all(calls)):
                if p.gpu and rep.get("engine") != "gpu":
                    most = ", ".join(f"{n} {what}" for what, n in GPU.LIMITS.items())
                    ctx.log(f"sim {p.tag}: past the GPU solver's limits ({most} a solve), solved on the CPU "
                            f"({rep.get('engine')})")
                writes += p.key(res)
                keyed.update((p.m.arm.name, b) for b in p.chains.bones)
                mem = p.mem
                mem["pen"] = max(mem["pen"], float(res["pen"][k0:, 0].max()))
                mem["info"]["passes"].append({"level": lv, "chains": len(mem["levels"][lv]), "bones": len(p.chains),
                                              "near": len(p.near_items), "engine": rep.get("engine"),
                                              "seconds": (rep.get("seconds") or {}).get("total"),
                                              "timing": rep.get("seconds"), "report": rep.get("report"),
                                              **({"loop": rep["loop"]} if rep.get("loop") else {})})
                solves.append({"tag": p.tag, "kind": "strands", **rep["cache"], "armature": p.m.arm.name,
                               "bones": list(p.chains.bones), "frame0": ctx.frame0})
                mem["info"]["bones"] += len(p.chains)
            ctx.sc.key_many(writes)
    for s in solves:                                    # the action the keys went into (made by the first key)
        s["action"] = ctx.sc.objects[s["armature"]].animation_data.action.name
    for mem in members:
        info = mem["info"]
        info["penetration_mm_max"] = round(mem["pen"] * 1000, 2)
        ctx.log("sim", mem["name"], json.dumps({k: v for k, v in info.items() if k != "passes"}, ensure_ascii=False),
                [(p["level"], p["chains"], p["bones"], p["near"], p["seconds"]) for p in info["passes"]])
    late = cords if solving is None else []         # sampled in the straps' walk, solved meanwhile
    straps, solved = simulate_straps(ctx, late)
    solving = solving or solved
    if cords:
        out["cables"] = simulate_cables(ctx, cords, solving)
        solves += [{"tag": f"cable-{pname}", "kind": "cable", **out["cables"][pname]["cache"], "object": obj.name}
                   for pname, obj, *_ in cords]
    if straps:
        out["straps"] = straps
        solves += [{"tag": f"strap-{pname}", "kind": "strap", **rep["cache"],
                    "object": ctx.props[pname].worn["strap"]["object"]} for pname, rep in straps.items()]
    if solves:
        out["solves"] = solves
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
        obj = ctx.sc.objects.get(cs.get("object", f"{pname}_cable"))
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


def _cable_calls(ctx, jobs, sampled=None):
    """Every cord's solve (Ctx.solve_all's calls), its sources sampled in one pass over the frames (or taken from
    `sampled`: (pos, rot, the column of each source), a walk that read them too): on the card where mkr-solve is built
    (as the hair's engine "auto")."""
    srcs = [s for job in jobs for s in job[3]]
    if sampled is None:
        pos, rot = sample_sources(srcs, ctx.frames, "sim.cables")
        cols = list(range(len(srcs)))
    else:
        pos, rot, cols = sampled
    module = "mkmmd.solvers.cable_gpu" if gpu_solver() else "mkmmd.solvers.cable"
    calls, at = [], 0
    for pname, obj, shape, sources, spec in jobs:            # each cord's columns, as its own pass gave them
        c = cols[at:at + len(sources)]
        at += len(sources)
        calls.append((module, {"shape": shape, "src_pos": np.ascontiguousarray(pos[:, c]),
                               "src_quat": np.moveaxis(ctx.sc.ext("sim").quats(ctx.sc, rot, c), 0, 1).copy()},
                      spec, f"cable-{pname}"))
    return calls


def cable_solves(ctx, jobs, sampled=None):
    """Sample the cords' sources (or take them from `sampled`, `_cable_calls`) and start their solves (Ctx.solve_all)
    on a thread: a future of its results."""
    calls = _cable_calls(ctx, jobs, sampled)
    pool = ThreadPoolExecutor(1)
    solving = pool.submit(ctx.solve_all, calls)
    pool.shutdown(wait=False)
    return solving


def _cables_beside_hair(ctx, jobs, members):
    """Whether the cords are sampled in the hair's first walk and solved beside the hair's solves (`cable_solves`):
    when nothing they read (`_support`) moves with a bone the hair keys, and the card takes the two runs in turn. False
    when they must wait for the hair's keys (a body on a simulated skirt bone), said in the log."""
    if not jobs:
        return False
    keyed = {(m["m"].arm.name, b) for m in members for pieces in m["levels"].values() for c in pieces
             for b in c["bones"]}
    hit = _support([s for job in jobs for s in job[3]]) & keyed
    if hit:
        ctx.log(f"cables: solved after the hair: they read {len(hit)} bones it keys "
                f"({', '.join(f'{a}:{b}' for a, b in sorted(hit)[:3])}{' ...' if len(hit) > 3 else ''})")
        return False
    return True


def simulate_cables(ctx, jobs, solving):
    """Swing the cords `jobs` (cable_jobs) with mkmmd.solvers.cable_gpu or mkmmd.solvers.cable, their solves `solving`
    (cable_solves): from the hung shape (the pose stage's), the plug follows the jack on every frame and the cord falls
    against the wearer's collision bodies (all but the hair's, ears' and tail's) and the floor it was hung on (the
    wearer's root at the settled base pose: keys may lift her off it). The curve gets a control point every few
    centimetres, keyed on every frame (LINEAR), in place of the hook that only dragged its top. Every cord's sources are
    sampled in one pass over the frames and the cords are solved side by side."""
    out, writes = {}, []                               # every cord's keys in one write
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
        sp.points.foreach_set("co", np.c_[x[k0], np.ones(len(x[k0]))].ravel())
        for md in [md for md in obj.modifiers if md.type == "HOOK"]:
            obj.modifiers.remove(md)
        writes += [(cu, f"splines[0].points[{i}].co", k, ctx.frames, x[:, i, k], {"interp": "LINEAR"})
                   for i in range(x.shape[1]) for k in range(3)]
        out[pname] = rep
        ctx.log("cable", pname, json.dumps(rep))
    ctx.sc.key_many(writes)
    return out


STRAP_SUBSTEPS = 8
STRAP_SETTLE_S = 1.0


def simulate_straps(ctx, cords=()):
    """Let the strap of every worn prop whose wear `strap` has not `sim = false` move as a band does (docs/design.md:
    Playing a worn guitar) with mkmmd.solvers.strap_gpu where mkr-solve is built (as the hair's engine "auto"), else
    mkmmd.solvers.strap: where it lies on its wearer her skin carries it (a helper mesh skinned like her says where, on
    every frame), at the buttons the prop holds it, and the runs between hang with the strap's `slack`, swing and settle.
    The band's mesh is then played from a point cache beside the scene (<blend>.wear/<strap>.pc2, a Mesh Cache
    modifier), in place of the one stiff shape that rode the prop; the band's frames are kept in the cache by the key
    of what makes them (<cache>/strap_frames), so a build into another folder links them. Every strap is sampled in one pass over the frames
    and the straps are solved side by side (on the card in one run). `cords` (cable_jobs): their sources read in the
    same walk and their solves started (cable_solves) before the straps'. Returns (the straps' reports, the cords'
    solving or None)."""
    from . import cloth as CLOTH
    from . import wear as WEAR
    out, jobs = {}, []
    sc = ctx.sc
    F = len(ctx.frames)
    for pname, prop in ctx.props.items():
        st = (getattr(prop, "worn", None) or {}).get("strap")
        if not st or not st["sim"]:
            continue
        m = ctx.cast[prop.worn["cast"]]
        path, normals = st["path"], st["normals"]
        real = np.isfinite(st["under"]).all(1)
        jobs.append({"pname": pname, "prop": prop, "m": m, "st": st, "obj": sc.objects[st["object"]],
                     "n": len(path), "real": real,
                     "skin": (m.arm, np.vstack([path, path + 0.02 * normals, np.where(real[:, None], st["under"], path)]),
                              st["bones"], np.tile(st["weights"], (3, 1)))})
    if not jobs:
        return out, cable_solves(ctx, cords) if cords else None
    req = Request()                                              # every strap in one walk, the cords' sources too
    for j in jobs:
        req.world(j["obj"])
    srcs = [s for job in cords for s in job[3]]
    got, skinned = sc.ext("cloth").skin_walk(sc, _request(srcs, req), ctx.frames, [j["skin"] for j in jobs])
    solving = None
    if cords:
        at = list(range(len(srcs)))
        pos, rot = np.zeros((F, len(srcs), 3)), np.empty((F, len(srcs), 3, 3))
        _take(sc, got, srcs, pos, rot, at)
        solving = cable_solves(ctx, cords, (pos, rot, at))
    for j, s in zip(jobs, skinned):                              # where her skin takes each point, in the world
        j["skinned"], j["W"] = s, got.matrix_world(j["obj"]).astype(np.float64)
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)   # noqa: E731
    gpu = gpu_solver()
    band_code = CA.code(WEAR, "band_mesh")                       # the band's code, in every strap's point cache key
    module, calls = "mkmmd.solvers.strap_gpu" if gpu else "mkmmd.solvers.strap", []
    for j in jobs:
        st, n, W, skinned = j["st"], j["n"], j["W"], j["skinned"]
        T = j["prop"].worn["T"]                                  # the band as built: in the prop's frame (T is orthonormal)
        own, own_n = EX.mm(st["path"] - T[:3, 3], T[:3, :3]), EX.mm(st["normals"], T[:3, :3])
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
        nv = len(sc.geometry(obj).vertices)
        side = os.path.splitext(ctx.path(ctx.out))[0] + ".wear" if ctx.out else os.path.join(ctx.cache, "strap")
        os.makedirs(side, exist_ok=True)
        pc2 = os.path.join(side, f"{obj.name}.pc2")
        key = hashlib.sha256(json.dumps([rep["cache"]["key"], st["width"], st["thick"], nv, band_code]).encode()
                             + np.ascontiguousarray(W).tobytes()).hexdigest()   # the solve's key and the strap's frames
        if not _band_kept(pc2, key, F, nv):
            made = os.path.join(ctx.cache, "strap_frames", f"{key[:32]}.pc2")    # the band's frames by their key
            if not _pc2_holds(made, F, nv):
                Wi = EX.inv(W)                                   # the band on every frame, in the strap object's frame
                x = np.einsum("fij,fnj->fni", Wi[:, :3, :3], np.asarray(res["x"], float)) + Wi[:, None, :3, 3]
                nr = np.einsum("fij,fnj->fni", Wi[:, :3, :3], np.asarray(res["n"], float))
                X = band_frames(x, nr, st["width"], st["thick"])
                if X.shape[1] != nv:
                    raise BuildError(f"prop {j['pname']!r}: the strap's mesh has {nv} points, its "
                                     f"frames {X.shape[1]}")
                os.makedirs(os.path.dirname(made), exist_ok=True)
                CLOTH.write_pc2(made, X)
            if os.path.exists(pc2 + ".key"):
                os.unlink(pc2 + ".key")
            _place(made, pc2)
            with open(pc2 + ".key", "w", encoding="utf-8") as fh:
                fh.write(key)
        mc = obj.modifiers.new("frames", "MESH_CACHE")
        mc.cache_format, mc.filepath, mc.frame_start = "PC2", pc2, float(ctx.frames[0])
        out[j["pname"]] = rep
        ctx.log("strap", j["pname"], json.dumps(rep))
    return out, solving


def _pc2_holds(path, frames, points):
    """Whether the point cache `path` is there with `frames` frames of `points` points."""
    try:
        return os.path.getsize(path) == 32 + 12 * frames * points
    except OSError:
        return False


def _place(src, dst):
    """The file `src` at `dst` (a new link to it, a copy where the file system links none), replacing what was there
    (a new file: what linked to the old one keeps it)."""
    tmp = f"{dst}.{os.getpid()}.tmp"
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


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


def band_frames(x, nr, width, thick):
    """The strap's band mesh points on every frame (F, V, 3): `wear.band_mesh(x[i], nr[i], width, thick).V` for each
    frame i, to the bit, in one pass of array operations over the frames (its `_tabs`, `_rings` and `shell.cage`'s
    fan caps, every operation the one they make per frame, the frames a leading axis). Only the norms of one vector
    (`np.linalg.norm` of a 1-D array is a dot product) are taken frame by frame."""
    from . import wear as WEAR
    from ...core import shell as SHL
    P, N = np.asarray(x, float), np.asarray(nr, float)
    F = len(P)
    share, taper = WEAR.STRAP_TAB                                # _tabs
    d = np.concatenate([np.zeros((F, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), axis=1)], 1)
    w = np.full(P.shape[:2], float(width))
    for along in (d, d[:, -1:] - d):
        s = np.clip(along / taper, 0.0, 1.0)
        w = np.minimum(w, width * (share + (1.0 - share) * s * s * (3.0 - 2.0 * s)))
    rho = 0.5 * share * width
    turn = np.radians([8.0, 22.0, 40.0, 60.0, 80.0])
    k = len(turn)

    def tip(p, q):
        u = (p - q) / np.array([max(float(np.linalg.norm(v)), 1e-9) for v in p - q])[:, None]
        return p[:, None] + rho * np.cos(turn)[None, :, None] * u[:, None]

    band = np.concatenate([tip(P[:, 0], P[:, 1]), P, tip(P[:, -1], P[:, -2])[:, ::-1]], 1)
    faces = np.concatenate([np.repeat(N[:, :1], k, 1), N, np.repeat(N[:, -1:], k, 1)], 1)
    tw = 2.0 * rho * np.sin(turn)
    widths = np.concatenate([np.broadcast_to(tw, (F, k)), w, np.broadcast_to(tw[::-1], (F, k))], 1)
    r = 0.0016                                                   # _rings
    T = np.gradient(band, axis=1)
    T /= np.maximum(np.linalg.norm(T, axis=2), 1e-9)[..., None]
    Nn = faces - np.einsum("fij,fij->fi", faces, T)[..., None] * T
    Nn /= np.maximum(np.linalg.norm(Nn, axis=2), 1e-9)[..., None]
    for _ in range(3):
        Nn[:, 1:-1] = 0.25 * Nn[:, :-2] + 0.5 * Nn[:, 1:-1] + 0.25 * Nn[:, 2:]
        Nn -= np.einsum("fij,fij->fi", Nn, T)[..., None] * T
        Nn /= np.maximum(np.linalg.norm(Nn, axis=2), 1e-9)[..., None]
    B = np.cross(T, Nn)
    sec = SHL.rrect(width, thick, r, 3)
    across = widths / width
    G = band[:, :, None, :] + (across[:, :, None, None] * sec[None, None, :, 0:1]) * B[:, :, None, :] \
        + (sec[None, None, :, 1:2] + thick / 2.0) * Nn[:, :, None, :]
    out = [G.reshape(F, -1, 3)]                                  # cage(closed, caps=("fan", "fan")): two rings and a centre
    for ring, d in ((G[:, 0], G[:, 0].mean(1) - G[:, 1].mean(1)), (G[:, -1], G[:, -1].mean(1) - G[:, -2].mean(1))):
        axis = d / np.array([max(np.linalg.norm(v), SHL.EPS) for v in d])[:, None]
        c = ring.mean(1)[:, None]
        bulge = 0.0
        for kk in (1, 2):
            t = 1.0 - kk / 3.0
            out.append(c + (ring - c) * t + axis[:, None] * (bulge * (1 - t * t)))
        out.append(c + axis[:, None] * bulge)
    return np.concatenate(out, 1)
