"""Strands: deterministic secondary motion (hair, ears, tails, skirts, ribbons...) from sampled arrays: numpy, with
optional numba kernels. Never imports bpy.

Bullet running a model's authored rig is tuned for dance: in a calm close-up its frame-to-frame noise is larger than the
hair's real motion, locks jut out when the head tilts, and nothing in it knows about the hands, a pen, the furniture or
the wind. This solver reads the same authored data (rig.json chains and bodies) and simulates it deterministically, so a
resting lock stays still and the result is plain keys. It is a port to arrays of an earlier solver (see "port notes").

Model (position-based strands)
  chains     geom.Chains: one particle per chain bone at the end of its segment (= the head of its simulated child; a
             leaf continues its chain); it hangs from the chain's anchor bone. The caller puts head / end in world
             space.
  colliders  geom.Shapes: the model's other bodies and the scene's shapes riding on their sources. A pair is skipped
             when the particle already overlaps the body at rest, near the root for the body it hangs from, and for the
             PMX collision masks (geom.enable_matrix).
  per substep  verlet prediction with gravity and air drag toward the air velocity -> a pull toward the rest shape
             relative to the parent segment (strength: the sag angle a horizontal segment settles at under gravity) ->
             ITERS rounds of SWEEPS segment-length sweeps (Gauss-Seidel along the strand, both ends move, so tips keep
             their inertia) and collisions of three points per segment against the smooth union of all shapes
             (log-sum-exp soft minimum, SMOOTH: the normal is continuous, so a lock in the crease between two bodies
             settles) -> an exact length projection (follow the leader: root to tip, each particle to its rest distance
             from its parent) -> velocities, damped relative to the rest shape (zeta), capped, and by friction while
             touching. The first frame is settled under gravity.
  targets    the rest-shape targets the damping and the speed cap measure against ride their parents' current frames.
             A strand pinched near its root (a dancer's arm sweeping it against her back) has those frames flap, and the
             targets below would swing at tens of m/s and fling the strand with them: a target's velocity is held within
             TARGET_SPEED of the velocity it would have riding rigidly with the chain's anchor (rarely reached otherwise:
             a long lock swinging hard moves its targets at a few m/s against the head).
  inextensible  every substep ends with exact segment lengths, so the particles ARE the forward kinematics of the keyed
             bones (which keep their rest length) and the penetration reported is the penetration that renders. Under
             strong forcing (wind, a fast carrier) sweeps alone leave 3-20 % stretch, and rendered bones then end far
             from the particles. Pure follow-the-leader kills the velocity that would stretch a segment and whips the
             tips; the tension that shortened a child also pulls its parent (dynamic FTL, Mueller et al. 2012: parent
             velocity -= FTL_DAMP * the child's move / dt), which keeps the swing: a strand in a 22 m/s carrier's wind is
             half as jerky (median) and four times calmer at the 95th percentile than with FTL_DAMP = 0.
  sheets     `lateral` (0..1, default 0.5 for skirts and for chains the rig ties, 0 elsewhere) ties chains into a
             cloth: chains the rig description ties sideways (a chain's `ties`, from the joints between their bodies:
             a row along a sleeve as well as a ring) are neighbours as tied; the other chains of a sheet-like family are
             found from the rest positions (ring_neighbours: the chains of a family ordered by the angle of their roots
             around the skirt's axis, a ring when no slit interrupts it). The particles of the same row of neighbours
             are held at their rest distance (a distance constraint per iteration removing `lateral` of the error: the
             cloth stretches and bunches under contact instead of splaying apart or collapsing), and the cloth between
             the chains, sampled like a chain's own segments at the midpoints of each pair of segments, is pushed out of
             the shapes by the two particles of the pair (`lateral_collide`, default 1): the visible surface that
             skinning interpolates between chains no longer sinks into a seat or a thigh. A sheet also collides with the
             body it hangs from near its roots (`anchor_free` 0 instead of the global zone, unless set per family). A
             midpoint skips what either chain skips and what it overlaps at rest. Linked chains advance together (one
             thread per ring); with lateral 0 chains stay independent and results are those of the uncoupled solver.
             Penetration (pen, worst) includes the cloth midpoints.
  shear      `shear` (0..1, default 0: none) holds a tied sheet against shearing: each particle of two linked chains
             is held at its rest distance from the particle one row up in the other chain (the first row from the other
             chain's root head, which rides the anchor), in the pass of the lateral ties, removing `shear` of the error.
             The lateral ties alone keep each row's width but let every quad of cloth between two chains shear, so a
             ring of chains may turn round its anchor as a whole: a seated figure's thighs rising level into a short
             skirt push its chains sideways and it turns round her waist and folds up there. Shear 0 adds nothing.
  inertia    `inertia` (0..1, default 1) is the share of its anchor's motion a strand feels. Each substep first carries
             the particles, their velocities and their rest-shape targets along by the rest of the anchor's move since
             the last substep (1 - inertia of its turn about the chain's root, and of the root's shift), so the strand
             swings only with the share left: a game engine's inertia scale. A character who spins faster than cloth
             could follow (145 deg in four frames) flares a skirt half as far at 0.5; 0 carries the strand rigidly, and
             only gravity, the air and contacts move it.
  bend_max   most a segment turns (deg) away from its rest shape on its parent, a joint's limit as a PMX joint sets
             one: the last shape pass of each substep turns a segment back into that cone about its rest direction
             (lengths kept). A sheet pinched between a resting hand and a thigh then drapes around the hand instead of
             folding over on itself, where a segment near a half turn leaves its frame, and so its children's targets,
             undefined.
  output     world rotation deltas D (bone world = D @ rest), keyed bone-locally by `local_quats`.
  engines    numpy: whole chains at once, level by level (the reference; minutes for 160 bones x 900 frames x 10
             substeps). numba (pip install 'mk-mmd[fast]', used when present): one chain at a time in compiled loops,
             chains on threads (seconds). Same dynamics and the same results to rounding (~1e-14 m) until a contact
             amplifies it; chains never interact, so a result does not depend on which other chains are simulated.
  port notes the constants and the order of operations are those of the earlier solver this was ported from, with
             deliberate differences: collision pushes are always applied (it skipped them in the iterations where no particle
             anywhere touched anything: pushes <= 1e-7 m); the numba kernels skip shapes that weigh < e^-25 in the soft
             union (REACH); and, since VERSION 2, strands are inextensible (SWEEPS and the exact projection; the
             earlier solver left 0.7 % mean and up to 9 % stretch in a calm seated shot, up to 20 % in wind). Short calm
             hair (ears, bangs) agrees with it to ~0.01 deg; long hair draped on furniture differs by degrees because
             it no longer stretches.
  per-family parameters (`FAMILY_DEFAULTS`, override with `params={family: {...}}`)
    sag         (root_deg, tip_deg)  angle a horizontal segment settles at under gravity, root -> tip (small = keeps its
                                     modelled shape, large = hangs)
    drag        1/s                  air drag: velocity relaxes toward the air velocity (still air: toward 0)
    zeta        damping ratio of the motion relative to the rest shape (1: a jolt dies without ringing)
    radius      x the PMX body radius, capped at radius_max (m): the collision radius of a particle
    friction    1/s                  velocity damping while touching something
    wind_drag   1/s (default drag)   how strongly the air pushes the strand: it reaches wind_drag / drag of the air
                                     speed
    lateral     0..1 (skirt 0.5)     tie stiffness of neighbouring chains (above; TIE_LATERAL for chains the rig
                                     ties); 0 = independent chains
    lateral_collide  0 | 1           push the cloth between tied chains out of the shapes (default 1)
    shear       0..1 (default 0)     tie stiffness of a tied sheet against shearing (above); 0 = none
    anchor_free m (default global)   zone near the roots where the anchor's body is skipped; 0 for tied sheets
    inertia     0..1 (default 1)     the share of the anchor's motion the strand feels (above); 1 = all of it
    bend_max    deg (default none)   most a segment turns from its rest shape on its parent (above)
Wind (`Wind`)
  The air velocity at a point is: constant wind + carrier_vel * (1 - exposure) + gust + turbulence. `carrier_vel` is the
  world velocity of the vehicle the characters ride in; exposure is the share of its motion the air does NOT follow (0:
  the air rides along, a closed cabin; ~0.3 a convertible; 1: still air, the characters move through it). The air
  enters the dynamics as v <- v exp(-drag dt) + u (1 - exp(-wind_drag dt)) each substep (u: the air at the particle),
  the speed cap MAX_SPEED grows by the air speed relative to the carrier, and friction slows a lock against the
  carrier, so a carrier at constant velocity with exposure 0 changes nothing (Galilean invariance) while exposure > 0
  blows the hair back; the first frame is settled in the carrier's frame and the strands then move on with it. Gusts
  swell the speed along the wind direction; turbulence is a smooth divergence-free field of random Fourier modes of
  size `scale`, carried along with the mean air flow.

Command line (the build pipeline runs it as a subprocess):  python -m mkmmd.solvers.strands IN.npz OUT.npz
  IN.npz arrays   head, end (N,3) chain segment rest head / end in world space, in geom.Chains(rig, families) order
                  bone_rest_R (N,3,3) rest rotation of every chain bone in the same world placement
                  src_pos (F,S,3), src_quat (F,S,4 w x y z, unit, sign-continuous): posed world frames of the S sources
                  rest_R (S,3,3), rest_p (S,3): their rest frames in that placement (identity / zero for objects, world)
                  carrier_vel (F,3) optional world velocity of the vehicle the characters ride in
                  spec        JSON text: {
                    "rig": rig.json dict, "families": [chain families; omit = all chains], "armature": name,
                    "frames": [f0, f1] (F inclusive), "fps": 30, "substeps": 10, "settle_s": 1.5,
                    "sources": [[kind, owner, name], ...] in the order of the src_* / rest_* arrays; it must hold every
                        chain anchor ["bone", armature, anchor bone], model body bone and collider source,
                    "model_bodies": true (the rig's other bodies collide), "colliders": [resolved items of the `sample`
                        op's reply], "params": {family: {...}}, "wind": {...Wind spec...} | null,
                    "use_masks": false, "anchor_free": 0.25, "window": [a, b] frames the report covers (default all),
                    "engine": "auto" | "numpy" | "numba", "threads": null,
                    "loop": a frame (a clip that loops: its frame before clip time 0) or null: the frames after it are
                        simulated again from the state the last frame left (positions, velocities, targets), so they
                        go on from the clip's end; pose the body there as on the last frame,
                    "shapes_total": the shapes the scene had before the caller left out those that never come near
                        the chains (default: those given). The soft union's reach follows the count (a push is tried
                        within SMOOTH log(count + 1) of a shape, candidates gathered REACH beyond that), so a solve
                        given the near shapes and the scene's count is the whole scene's to the bit }
  OUT.npz         quats (F,N,4) bone-local rotations w x y z to key (sign-continuous), x (F,N,3) particle positions,
                  pen (F,3) per frame [deepest, median, bones deeper than 2 mm] penetration in metres, report (JSON
                  text: {"bones", "frames", "engine", "seconds", "report", "loop": {"frame", "residual_mm"} with a
                  loop: how far the second run's last frame lies from the first's}). Exit codes: 0 ok, 2 bad input, 3
                  the simulation went non-finite."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import geom

try:                                                 # pip install mk-mmd[fast]
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                    # not installed, or not built for this numpy
    HAVE_NUMBA = False

VERSION = 5                                          # bump when results change (cache keys)
GRAVITY = np.array([0.0, 0.0, -9.81])
SMOOTH = 0.01                                        # soft-union width (m): creases between shapes fill this much
ITERS = 4                                            # constraint + collision iterations per substep
SWEEPS = 4                                           # length-relaxation sweeps per iteration (cheap next to collisions)
FTL_DAMP = 1.0                                       # share of a length correction handed to the parent as velocity
PUSH_SPEED = 0.25                                    # most velocity (m/s) a collision push may give a particle
MAX_SPEED = 2.5                                      # most speed (m/s) a particle may have relative to its rest shape
TARGET_SPEED = 6.0                                   # most speed (m/s) a rest-shape target may have against its anchor
PUSH_CAP = 0.03                                      # largest single collision push (m)
LEVER_CAP = 1.5                                      # push multiplier for points nearer the root than the tip, at most
CONTACT_EPS = 1e-7                                   # a push longer than this (m) counts as touching
REACH = 25.0 * SMOOTH                               # a shape whose surface is this much (m) farther than the nearest
                                                    # weighs < e^-25 in the soft union: skipped by the numba kernels
RING_GAP = 2.5                                       # neighbouring chains: roots at most this x the median gap apart
RING_MAX_GAP = 2.2                                   # ... and at most this many radians (126 deg) apart
TIE_LATERAL = 0.5                                    # `lateral` of chains the rig ties, when their family sets none
BLOCK_BYTES = 48e6                                   # kinematics precomputed per block of frames: about this much memory

PARAM_KEYS = ("sag", "drag", "zeta", "radius", "radius_max", "friction", "wind_drag", "lateral", "lateral_collide",
              "shear", "anchor_free", "inertia", "bend_max")
FAMILY_DEFAULTS = {
    # tuned on a seated close-up: calm back hair (jitter ratio 0.38), lively side locks (0.68), stiff bangs and ears
    "ears":       dict(sag=(0.6, 1.2), drag=5.0, zeta=1.0, radius=0.45, radius_max=0.020, friction=10.0),
    "bangs":      dict(sag=(3.0, 8.0), drag=5.0, zeta=1.0, radius=0.5, radius_max=0.012, friction=10.0),
    "side_hair":  dict(sag=(12.0, 60.0), drag=5.0, zeta=0.7, radius=0.35, radius_max=0.010, friction=20.0),
    "back_hair":  dict(sag=(22.0, 90.0), drag=8.0, zeta=0.8, radius=0.5, radius_max=0.022, friction=25.0),
    # not tuned on a shot: physically plausible starting points
    "twintail":   dict(sag=(18.0, 85.0), drag=7.0, zeta=0.75, radius=0.5, radius_max=0.022, friction=22.0),
    "braid":      dict(sag=(15.0, 60.0), drag=8.0, zeta=0.9, radius=0.5, radius_max=0.022, friction=25.0),
    "hair":       dict(sag=(15.0, 70.0), drag=6.0, zeta=0.8, radius=0.5, radius_max=0.020, friction=20.0),
    "tail":       dict(sag=(10.0, 45.0), drag=4.0, zeta=0.6, radius=0.5, radius_max=0.040, friction=15.0),
    # a skirt: stiff, almost no air, its motion damped hard toward hers and its folds held to 30 degrees, so it goes with
    # her through walks, spins, falls and landings instead of flying up or crumpling round her waist (Rin's spins)
    "skirt":      dict(sag=(1.5, 5.0), drag=0.2, zeta=3.0, radius=0.5, radius_max=0.030, friction=12.0,
                       lateral=0.5, inertia=0.5, bend_max=30.0),
    "ribbon":     dict(sag=(20.0, 80.0), drag=3.5, zeta=0.5, radius=0.5, radius_max=0.010, friction=10.0),
    "breasts":    dict(sag=(1.0, 2.0), drag=8.0, zeta=1.0, radius=0.5, radius_max=0.050, friction=10.0),
    "sleeve":     dict(sag=(6.0, 25.0), drag=5.0, zeta=0.8, radius=0.5, radius_max=0.030, friction=15.0),
    "coat":       dict(sag=(8.0, 30.0), drag=5.0, zeta=0.9, radius=0.5, radius_max=0.040, friction=15.0),
    "accessory":  dict(sag=(15.0, 45.0), drag=5.0, zeta=0.8, radius=0.5, radius_max=0.020, friction=15.0),
    "other":      dict(sag=(10.0, 45.0), drag=5.0, zeta=0.8, radius=0.5, radius_max=0.020, friction=15.0),
}


def resolve_params(families, params=None):
    """{family: complete parameter dict} for the families present: FAMILY_DEFAULTS (unknown family: "other") overridden
    by params[family]. Unknown family or parameter names raise ValueError; wind_drag defaults to drag."""
    params = params or {}
    bad = sorted(set(params) - set(FAMILY_DEFAULTS))
    if bad:
        raise ValueError(f"strands: params for unknown families {bad} (have {sorted(FAMILY_DEFAULTS)})")
    out = {}
    for fam in dict.fromkeys(families):
        p = dict(FAMILY_DEFAULTS.get(fam, FAMILY_DEFAULTS["other"]))
        user = dict(params.get(fam) or {})
        bad = sorted(set(user) - set(PARAM_KEYS))
        if bad:
            raise ValueError(f"strands: unknown parameter(s) {bad} for {fam} (have {list(PARAM_KEYS)})")
        p.update(user)
        p.setdefault("lateral", 0.0)
        p.setdefault("lateral_collide", 1.0)
        p.setdefault("shear", 0.0)
        p.setdefault("inertia", 1.0)
        p.setdefault("bend_max", None)
        if p.get("anchor_free") is None:                # a coupled sheet also collides with the body it hangs from
            p["anchor_free"] = 0.0 if p.get("lateral", 0.0) > 0 else None
        sag = np.broadcast_to(np.asarray(p["sag"], float), (2,))
        p["sag"] = (float(sag[0]), float(sag[1]))
        p["wind_drag"] = p["drag"] if p.get("wind_drag") is None else p["wind_drag"]
        for key in PARAM_KEYS[1:]:
            if p.get(key) is not None:
                p[key] = float(p[key])
        if min(p["sag"]) < 0 or min(p["drag"], p["zeta"], p["friction"], p["wind_drag"]) < 0 or \
                min(p["radius"], p["radius_max"]) <= 0 or not 0.0 <= p["lateral"] <= 1.0 or \
                p["lateral_collide"] not in (0.0, 1.0) or not 0.0 <= p["shear"] <= 1.0 or \
                (p["anchor_free"] is not None and p["anchor_free"] < 0) or \
                not 0.0 <= p["inertia"] <= 1.0 or (p["bend_max"] is not None and not 0.0 < p["bend_max"] < 180.0):
            raise ValueError(f"strands: {fam}: sag, drag, zeta, friction, wind_drag must be >= 0, radius, radius_max "
                             f"> 0, lateral, shear and inertia within 0..1, lateral_collide 0 or 1 and bend_max between "
                             f"0 and 180 deg, got {p}")
        out[fam] = p
    return out


def ring_neighbours(root, tip, group=None, gap_factor=RING_GAP):
    """Pairs (a, b), a < b, of neighbouring chains of a sheet-like family (a skirt), from the rest positions of the
    chains' roots (n,3) and tips (n,3). The chains of one group (group: (n,) labels, default all) are ordered by the
    angle of their roots around the group's axis (the mean root-to-tip direction) through the centre of the circle the
    roots lie on (their centroid when no sane circle fits); consecutive chains are neighbours unless the angular gap
    between them is more than gap_factor times the median gap
    (a slit) or RING_MAX_GAP. The last links back to the first under the same test: a full skirt closes into a ring.
    A group of fewer than three chains has no neighbours."""
    root, tip = np.asarray(root, float).reshape(-1, 3), np.asarray(tip, float).reshape(-1, 3)
    group = np.zeros(len(root), int) if group is None else np.asarray(group)
    pairs = set()
    for g in np.unique(group):
        ids = np.where(group == g)[0]
        if len(ids) < 3:
            continue
        d = tip[ids] - root[ids]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        axis = d.mean(0)
        axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-6 else np.array([0.0, 0.0, -1.0])
        u = np.cross(axis, np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        rel = root[ids] - root[ids].mean(0)
        pts = np.stack([rel @ u, rel @ w], 1)
        mid = np.zeros(2)                                          # the circle centre: a slit must not shift the angles
        if len(ids) >= 3:
            sol, _, rank, _ = np.linalg.lstsq(np.column_stack([2.0 * pts, np.ones(len(ids))]), (pts ** 2).sum(1),
                                              rcond=None)
            if rank == 3 and np.linalg.norm(sol[:2]) <= 3.0 * max(float(np.abs(pts).max()), 1e-9):
                mid = sol[:2]
        ang = np.arctan2(pts[:, 1] - mid[1], pts[:, 0] - mid[0])
        order = np.argsort(ang, kind="stable")
        a = ang[order]
        gaps = np.diff(np.append(a, a[0] + 2.0 * np.pi))          # gap k: order[k] -> order[k + 1]; the last wraps round
        limit = min(gap_factor * float(np.median(gaps)), RING_MAX_GAP)
        for k in range(len(ids)):
            if gaps[k] <= limit + 1e-9:
                i, j = int(ids[order[k]]), int(ids[order[(k + 1) % len(ids)]])
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


# ---------------------------------------------------------------- wind
def _air_keys(value, width, what):
    """Keys of a wind value over time, (K, 1 + width) floats sorted by time, from [[t, v...], ...]; None for a value
    that holds (a number for `speed`, a vector for `direction`). Raises ValueError for anything else."""
    if not isinstance(value, (list, tuple)) or (value and not isinstance(value[0], (list, tuple)) and width > 1):
        return None
    try:
        k = np.asarray(value, float)
    except (TypeError, ValueError):
        k = np.zeros((0, 0))
    if k.ndim != 2 or len(k) == 0 or k.shape[1] != 1 + width or not np.isfinite(k).all():
        raise ValueError(f"wind: {what} is a number{'' if width == 1 else ' triple'} or keys "
                         f"[[t, {'v' if width == 1 else 'x, y, z'}], ...] of finite numbers, not {value!r}")
    return k[np.argsort(k[:, 0], kind="stable")]


class Wind:
    """Velocity of the air (world m/s) at a point and time. spec keys (all optional):
      direction [x,y,z]   where the air blows to (any length; default: against the carrier's motion, else +X), or keys
                          [[t, x, y, z], ...]: the way it blows turning over time, linear between them (each normalised;
                          two neighbours more than 168 degrees apart are refused: there is no way round), held outside
      speed               wind speed along it (m/s), or keys [[t, v], ...] linear between them and held outside them: a
                          wind that rises and falls (the air past a body that speeds up, slows down and turns)
      exposure            0..1, the share of the carrier's motion the air does not follow (default 0: it rides along)
      gust, gust_period   amplitude (m/s) and period (s, default 4) of a slow irregular swell of the speed along it
      turbulence, scale   rms speed (m/s) of a smooth divergence-free fluctuation and its eddy size (m, default 0.5)
      seed                random seed of gusts and turbulence (default 0)
    carrier_vel (F,3): world velocity of the vehicle the characters ride in, one row per frame at `fps`, linear in
    between, held after the last (None: standing still; a single (3,) vector is constant). Time t (and a key's t) is
    seconds from the first simulated frame. Air velocity = the wind's own (direction x speed) + carrier_vel * (1 -
    exposure) + gust + turbulence; the turbulence pattern drifts with the mean air flow (Taylor's frozen-eddy picture),
    so hair on a moving carrier meets new eddies.
    """
    KEYS = ("direction", "speed", "exposure", "gust", "gust_period", "turbulence", "scale", "seed")
    MODES = 16
    _GUST_AMP = np.array([0.6, 0.25, 0.15])          # three partials, peak <= 1
    _GUST_PERIOD = np.array([1.0, 0.6, 1.7])

    def __init__(self, spec, carrier_vel=None, fps=30.0):
        spec = {} if spec is None else dict(spec)
        bad = sorted(set(spec) - set(self.KEYS))
        if bad:
            raise ValueError(f"wind: unknown key(s) {bad} (have {list(self.KEYS)})")
        self.fps = float(fps)
        if not self.fps > 0:
            raise ValueError("wind: fps must be positive")
        self.carrier = None
        if carrier_vel is not None:
            c = np.asarray(carrier_vel, float)
            c = c.reshape(1, 3) if c.shape == (3,) else c
            if c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all():
                raise ValueError("wind: carrier_vel must be finite world velocities of shape (F, 3)")
            self.carrier = c
        self.exposure = float(spec.get("exposure", 0.0))
        self._speed = _air_keys(spec.get("speed", 0.0), 1, "speed")            # (K, 2) keys, or None: constant
        self.speed = float(self._speed[0, 1]) if self._speed is not None else float(spec.get("speed", 0.0))
        self.gust = float(spec.get("gust", 0.0))
        self.gust_period = float(spec.get("gust_period", 4.0))
        self.turbulence = float(spec.get("turbulence", 0.0))
        self.scale = float(spec.get("scale", 0.5))
        self.seed = int(spec.get("seed", 0))
        if not 0.0 <= self.exposure <= 1.0:
            raise ValueError(f"wind: exposure must be within 0..1, got {self.exposure}")
        if self.gust < 0 or self.turbulence < 0 or not self.gust_period > 0 or not self.scale > 0:
            raise ValueError("wind: gust, turbulence must be >= 0 and gust_period, scale > 0")
        d = spec.get("direction")
        self._dirs = _air_keys(d, 3, "direction") if d is not None else None    # (K, 4) keys, or None: one way
        if self._dirs is not None:
            norm = np.linalg.norm(self._dirs[:, 1:], axis=1)
            if not norm.min() > 1e-9:
                raise ValueError("wind: a direction key needs three finite numbers, not all zero")
            self._dirs[:, 1:] /= norm[:, None]
            if (np.einsum("kj,kj->k", self._dirs[1:, 1:], self._dirs[:-1, 1:]) < -0.978).any():
                raise ValueError("wind: two direction keys more than 168 degrees apart have no way round: key a "
                                 "direction between them")
            d = self._dirs[0, 1:]
        if d is None:
            mean_c = self.carrier.mean(0) if self.carrier is not None else np.zeros(3)
            d = -mean_c if np.linalg.norm(mean_c) > 1e-6 else (1.0, 0.0, 0.0)
        d = np.asarray(d, float)
        if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-9:
            raise ValueError("wind: direction needs three finite numbers, not all zero")
        self.direction = d / np.linalg.norm(d)
        self.constant = self.direction * self.speed
        self.keyed = self._speed is not None or self._dirs is not None
        rng = np.random.default_rng(self.seed)       # the same draws whatever the amplitudes: they only scale
        self._g_phase = 2.0 * np.pi * rng.random(3)
        m = self.MODES
        cz, az = 2.0 * rng.random(m) - 1.0, 2.0 * np.pi * rng.random(m)
        n = np.stack([np.sqrt(1.0 - cz * cz) * np.cos(az), np.sqrt(1.0 - cz * cz) * np.sin(az), cz], 1)
        lam = self.scale * np.exp(np.log(0.5) + np.log(4.0) * rng.random(m))          # eddy sizes scale/2 .. 2 scale
        e = 2.0 * rng.random((m, 3)) - 1.0
        e -= n * np.einsum("mj,mj->m", e, n)[:, None]
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        kv = (2.0 * np.pi / lam)[:, None] * n
        ae = (self.turbulence * np.sqrt(2.0 / m)) * e                              # rms |u| = turbulence
        ph = 2.0 * np.pi * rng.random(m)
        om = np.where(rng.random(m) < 0.5, -1.0, 1.0) * 2.0 * np.pi * self.turbulence / lam * (0.5 + rng.random(m))
        self.modes = (kv, ae, ph, om)
        self._disp = None
        if self.carrier is not None or self.keyed:    # drift of the eddy pattern: integral of the mean air velocity
            n = len(self.carrier) if self.carrier is not None else 1
            if self.keyed:                            # on frames until the last key, linear after it
                last = max(float(k[-1, 0]) for k in (self._speed, self._dirs) if k is not None)
                n = max(n, int(np.ceil(max(last, 0.0) * self.fps)) + 2)
            tg = np.arange(n) / self.fps
            mv = self.steady_at(tg) + self.carrier_at(tg) * (1.0 - self.exposure)
            self._disp = np.zeros_like(mv)
            self._disp[1:] = np.cumsum(0.5 * (mv[1:] + mv[:-1]), axis=0) / self.fps
            self._mv = mv

    def direction_at(self, ts):
        """(T,3) the unit way the wind blows at times ts (s): `direction`, or its keys."""
        ts = np.atleast_1d(np.asarray(ts, float))
        if self._dirs is None:
            return np.tile(self.direction, (len(ts), 1))
        d = np.stack([np.interp(ts, self._dirs[:, 0], self._dirs[:, c]) for c in (1, 2, 3)], 1)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def steady_at(self, ts):
        """(T,3) the wind's own velocity at times ts (s), without the carrier, gusts and turbulence: its direction times
        its speed, each constant or keyed."""
        ts = np.atleast_1d(np.asarray(ts, float))
        if not self.keyed:
            return np.tile(self.constant, (len(ts), 1))
        speed = np.full(len(ts), self.speed) if self._speed is None else np.interp(ts, *self._speed.T)
        return self.direction_at(ts) * speed[:, None]

    def carrier_at(self, ts):
        """(T,3) carrier velocity at times ts (s)."""
        ts = np.atleast_1d(np.asarray(ts, float))
        if self.carrier is None:
            return np.zeros((len(ts), 3))
        last = len(self.carrier) - 1
        s = np.clip(ts * self.fps, 0.0, float(last))
        i0 = np.minimum(np.floor(s).astype(int), last)
        i1 = np.minimum(i0 + 1, last)
        a = (s - i0)[:, None]
        return self.carrier[i0] * (1.0 - a) + self.carrier[i1] * a

    def mean_at(self, ts):
        """(T,3) air velocity at times ts without turbulence: the wind's own + carrier * (1 - exposure) + gust (along
        the way the wind blows then)."""
        ts = np.atleast_1d(np.asarray(ts, float))
        out = self.steady_at(ts) + self.carrier_at(ts) * (1.0 - self.exposure)
        if self.gust:
            ph = 2.0 * np.pi * ts[:, None] / (self.gust_period * self._GUST_PERIOD)[None] + self._g_phase
            out = out + (self.gust * (np.cos(ph) @ self._GUST_AMP))[:, None] * self.direction_at(ts)
        return out

    def displacement_at(self, ts):
        """(T,3) how far the mean air flow (the wind's own + carrier part, no gust) has carried the turbulence by ts."""
        ts = np.atleast_1d(np.asarray(ts, float))
        if self._disp is None:
            return self.constant[None] * ts[:, None]
        last = len(self._disp) - 1
        i0 = np.clip(np.floor(ts * self.fps).astype(int), 0, last)
        i1 = np.minimum(i0 + 1, last)
        tau = (ts - i0 / self.fps)[:, None]
        return self._disp[i0] + self._mv[i0] * tau + 0.5 * self.fps * (self._mv[i1] - self._mv[i0]) * tau * tau

    def fluctuation(self, X, disp, t):
        """(M,3) turbulent velocity at world points X for pattern drift `disp` (3,) at time t."""
        if not self.turbulence:
            return np.zeros_like(X)
        kv, ae, ph, om = self.modes
        return np.cos((X - disp) @ kv.T + ph + om * t) @ ae

    def velocity(self, t, X):
        """Air velocity (M,3) at world points X (M,3) at time t seconds."""
        X = np.asarray(X, float)
        single = X.ndim == 1
        X = X.reshape(-1, 3)
        t = float(t)
        u = self.mean_at([t])[0] + self.fluctuation(X, self.displacement_at([t])[0], t)
        return u[0] if single else u


# ---------------------------------------------------------------- what simulate returns
class Result:
    """frames (f0, f1); per frame and chain bone (chains' order): x (F,N,3) particle = segment end, D (F,N,3,3) world
    rotation delta of the bone (bone world = D @ rest), anchor_pos (F,N,3) / anchor_rot (F,N,3,3) the posed anchor
    frame of each bone's chain and anchor_rest_rot (N,3,3) its rest rotation; pen (F,3) [deepest, median, bones deeper
    than 2 mm] penetration (m); worst [(depth m, bone, shape label)] per frame; labels of the shapes (floor last);
    engine ("numba" | "numpy") and timings {setup, settle, run} in seconds."""


# ---------------------------------------------------------------- the model: constants of one simulation
class _Out:
    """Frames recorded by an engine: xs (F,N,3) particles, Ds (F,N,3,3) bone frames, dep (F,N) deepest penetration of
    each bone's sample points (m; < 0: clear) and who (F,N) the id of that shape."""


class _Block:
    """Kinematics of R consecutive substeps: chain-root positions / frames, shape geometry, air."""


def _rows(a, R, n):
    return np.asarray(a).reshape((R, n) + np.shape(a)[1:])


def _world_rows(P, Rs, ps):
    """geom.world for R samples at once: Rs (R,S,3,3), ps (R,S,3) -> {kind: geom.world's tuple, leading R axis}."""
    R, S = ps.shape[:2]
    off = (np.arange(R) * S)[:, None]
    PT = {}
    for kind, d in P.items():
        n = d["n"]
        e = {"n": R * n}
        if n:
            e["src"] = (d["src"][None] + off).reshape(-1)
            for key in ("c", "a", "b", "M", "half", "R", "rnd", "hh"):
                if key in d:
                    e[key] = np.tile(d[key], (R,) + (1,) * (d[key].ndim - 1))
        PT[kind] = e
    W = geom.world(PT, Rs.reshape(R * S, 3, 3), ps.reshape(R * S, 3))
    out = {}
    for kind, w in W.items():
        n = P[kind]["n"]
        out[kind] = tuple(tuple(_rows(a, R, n) for a in x) if isinstance(x, tuple) else _rows(x, R, n) for x in w)
    return out


def _world_row(Wb, r):
    return {kind: tuple(tuple(a[r] for a in x) if isinstance(x, tuple) else x[r] for x in w) for kind, w in Wb.items()}


def _turn_share(R, s):
    """(n,3,3) rotations R turned by the share s (n,) of their angle about the same axis (s = 0: the identity). The axis
    and angle come from R's skew part and trace, as _nb_turn_share takes them."""
    v = 0.5 * np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)    # sin(a) axis
    sn = np.linalg.norm(v, axis=1)
    a = s * np.arctan2(sn, 0.5 * (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0))
    K = geom.skew(v / np.maximum(sn, 1e-300)[:, None])
    return np.eye(3)[None] + np.sin(a)[:, None, None] * K + (1.0 - np.cos(a))[:, None, None] * (K @ K)


def _cone(u, t, cmax):
    """Unit directions u (n,3) turned toward the unit directions t (n,3) until they are within acos(cmax) (n,) of them
    (bend_max); rows already inside are left alone. Returns the rows that moved."""
    c = np.einsum("ij,ij->i", u, t)
    out = (c < cmax) & (cmax > -1.0)                    # a cone of half a turn or more is no limit, whatever c says
    if out.any():
        tt, w = t[out], u[out] - c[out, None] * t[out]
        wn = np.linalg.norm(w, axis=1)
        flat = wn < 1e-9                                # turned right round: bend toward any side
        if flat.any():
            w[flat] = np.cross(tt[flat], np.where(np.abs(tt[flat, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
            wn[flat] = np.linalg.norm(w[flat], axis=1)
        cm = cmax[out]
        u[out] = cm[:, None] * tt + (np.sqrt(1.0 - cm * cm) / wn)[:, None] * w
    return out


def _edge_colours(a, b):
    """Greedy colours of the ties (a[k], b[k]) in their order, no particle twice in a colour: the stable order that
    sorts the ties by colour and each colour's run [start, stop) in it (Gauss-Seidel moves a whole colour at once)."""
    colour, used = np.zeros(len(a), int), {}
    for k in range(len(a)):
        taken = used.setdefault(int(a[k]), set()) | used.setdefault(int(b[k]), set())
        colour[k] = next(c for c in range(len(taken) + 1) if c not in taken)
        used[int(a[k])].add(int(colour[k]))
        used[int(b[k])].add(int(colour[k]))
    order = np.argsort(colour, kind="stable")
    colour = colour[order]
    return order, ([(int(np.searchsorted(colour, c)), int(np.searchsorted(colour, c, "right")))
                    for c in range(int(colour.max()) + 1)] if len(a) else [])


class _Model:
    def __init__(self, chains, shapes, src_pos, src_quat, rest_R, rest_p, anchor_src, params, frames, rig, fps,
                 substeps, wind, use_masks, anchor_free, gravity=None):
        f0, f1 = int(frames[0]), int(frames[1])
        self.f0, self.F = f0, f1 - f0 + 1
        self.gscale = np.ones(self.F) if gravity is None else np.asarray(gravity, float).reshape(-1)
        if self.gscale.shape != (self.F,) or not np.isfinite(self.gscale).all():
            raise ValueError(f"strands: gravity is one finite scale per frame ({self.F}), got {self.gscale.shape}")
        N, S = len(chains), len(shapes.sources)
        F = self.F
        if N == 0:
            raise ValueError("strands: no chain bones to simulate")
        if F < 1 or substeps < 1 or not fps > 0:
            raise ValueError(f"strands: need f0 <= f1, substeps >= 1 and fps > 0 (got {frames}, {substeps}, {fps})")
        self.src_pos, self.src_quat = np.asarray(src_pos, float), np.asarray(src_quat, float)
        self.rest_R, self.rest_p = np.asarray(rest_R, float), np.asarray(rest_p, float)
        self.a_src = np.asarray(anchor_src, int)
        for name, shp in (("src_pos", (F, S, 3)), ("src_quat", (F, S, 4)), ("rest_R", (S, 3, 3)), ("rest_p", (S, 3)),
                          ("a_src", (N,))):
            a = getattr(self, name)
            if a.shape != shp:
                raise ValueError(f"strands: {name if name != 'a_src' else 'anchor_src'} has shape {a.shape}, expected "
                                 f"{shp} for {F} frames, {S} sources, {N} chain bones")
            if not np.isfinite(a).all():
                raise ValueError(f"strands: {name} has non-finite values")
        if (np.abs(np.linalg.norm(self.src_quat, axis=2) - 1.0) > 1e-3).any():
            raise ValueError("strands: src_quat must be unit quaternions (w x y z)")
        if F > 1 and (np.einsum("fsj,fsj->fs", self.src_quat[1:], self.src_quat[:-1]) < 0).any():
            raise ValueError("strands: src_quat must be sign-continuous (negate q where it flips from the last frame)")
        if wind is not None and not isinstance(wind, Wind):
            raise TypeError("strands: wind must be a strands.Wind or None")
        if wind is not None and abs(wind.fps - fps) > 1e-9 * fps:
            raise ValueError(f"strands: the wind was built for {wind.fps} fps but the simulation runs at {fps}")
        if self.a_src.min() < 0 or self.a_src.max() >= S:
            raise ValueError(f"strands: anchor_src must index the {S} sources")
        self.N, self.S, self.fps, self.substeps, self.wind = N, S, float(fps), int(substeps), wind
        self.dt = dt = 1.0 / (fps * substeps)
        self.bones, self.family = list(chains.bones), list(chains.family)
        # ---- per-bone constants
        par = self.par = np.asarray(chains.parent, int)
        if (par >= np.arange(N)).any():
            raise ValueError("strands: chain bones must come after their parents (geom.Chains order)")
        kids = np.bincount(par[par >= 0], minlength=N)
        if kids.max() > 1:
            raise ValueError(f"strands: branching chains are not supported (bone {self.bones[int(np.argmax(kids))]})")
        level = np.zeros(N, int)
        for i in range(N):
            level[i] = 0 if par[i] < 0 else level[par[i]] + 1
        self.levels = [np.where(level == lv)[0] for lv in range(level.max() + 1)]
        self.child = np.full(N, -1)
        self.child[par[par >= 0]] = np.where(par >= 0)[0]
        self.roots = self.levels[0]
        self.rpos = np.full(N, -1)
        self.rpos[self.roots] = np.arange(len(self.roots))
        self.has_par = par >= 0
        self.head, self.end = np.asarray(chains.head, float), np.asarray(chains.end, float)
        self.seg = seg = self.end - self.head
        self.L = L = np.linalg.norm(seg, axis=1)
        if not (np.isfinite(seg).all() and (L > 1e-9).all()):
            raise ValueError("strands: chain segments must be finite and longer than 1 nm (head != end)")
        self.d0 = seg / L[:, None]
        below = np.zeros(N)
        for i in range(N - 1, -1, -1):
            below[i] = 0 if self.child[i] < 0 else below[self.child[i]] + 1
        s_chain = level / np.maximum(level + below, 1)
        pr = resolve_params(self.family, params)
        fam = self.family
        # chains the rig ties sideways (rig.json `ties`): their roots' rows, as pairs
        root_row = {self.bones[r]: k for k, r in enumerate(self.roots)}
        self.tie_pairs = sorted({(min(a, b), max(a, b)) for c in (rig or {}).get("chains", [])
                                 for a in [root_row.get(c.get("root"))] if a is not None
                                 for b in (root_row.get(t) for t in c.get("ties", ())) if b is not None and b != a})
        tied_row = np.zeros(len(self.roots), bool)
        for a, b in self.tie_pairs:
            tied_row[[a, b]] = True
        user = params or {}

        def get(key):
            return np.array([pr[f][key] for f in fam], float)

        sag = np.radians([pr[f]["sag"][0] + (pr[f]["sag"][1] - pr[f]["sag"][0]) * s for f, s in zip(fam, s_chain)])
        self.rad = np.minimum(np.asarray(chains.radius, float) * get("radius"), get("radius_max"))
        with np.errstate(divide="ignore"):
            self.alpha = np.clip(9.81 * dt * dt / (L * sag), 0.0, 1.0)
        self.decay = np.exp(-get("drag") * dt)
        self.wgain = 1.0 - np.exp(-get("wind_drag") * dt)
        self.stick = np.exp(-get("friction") * dt)          # contact friction: velocity kept per substep while touching
        # structural damping: motion relative to the rest-shape target (i.e. relative to the head) is damped at ratio
        # zeta of the segment's own frequency sqrt(alpha)/dt, so stiff parts (ears, bangs) follow a jolt without ringing
        self.sdecay = np.exp(-2.0 * get("zeta") * np.sqrt(self.alpha))
        self.heavy = np.full(N, np.exp(-30.0 * dt))          # settling damping
        self.sweeps, self.ftl = int(SWEEPS), float(FTL_DAMP)
        # inertia: each substep carries a strand along by the share `carry` of its anchor's move (no carry: 1 - inertia
        # = 0 everywhere, the dynamics untouched); bend_max: the cone a segment keeps about its rest direction on its
        # parent, as a cosine (-2: no limit)
        self.carry = 1.0 - get("inertia")
        self.carry_root = self.carry[self.roots]
        self.carries = bool((self.carry > 0).any())
        self.bend_cos = np.array([-2.0 if pr[f]["bend_max"] is None else np.cos(np.radians(pr[f]["bend_max"]))
                                  for f in fam])
        self.bends = bool((self.bend_cos > -1.5).any())
        root_of = np.arange(N)
        for i in range(N):
            if par[i] >= 0:
                root_of[i] = root_of[par[i]]
        self.row = self.rpos[root_of]                       # each bone's chain: its row of the per-root kinematics
        # ---- anchors
        self.a_root = self.a_src[self.roots]
        self.root_local = np.einsum("kji,kj->ki", self.rest_R[self.a_root],
                                    self.head[self.roots] - self.rest_p[self.a_root])
        self.rest_root_T = np.transpose(self.rest_R[self.a_root], (0, 2, 1))
        # ---- shapes and collision enables
        self.P = P = shapes.pack()
        self.floor_z = shapes.floor_z
        self.K = sum(P[k]["n"] for k in geom.KINDS)
        self.samples = geom.SAMPLES
        self.own = np.repeat(np.arange(N), len(self.samples))
        self.frac = np.tile(self.samples, N)
        self.rr = self.rad[self.own]
        rest_W = geom.world(P, self.rest_R, self.rest_p)
        af = np.array([anchor_free if pr[f]["anchor_free"] is None else pr[f]["anchor_free"] for f in fam], float)
        tied = tied_row[self.row]                         # a tied sheet collides with what it hangs from, unless set
        unset_af = np.array([(user.get(f) or {}).get("anchor_free") is None for f in fam], bool)
        af = np.where(tied & unset_af, 0.0, af)
        enable = {}
        for v in dict.fromkeys(af.tolist()):            # the zone near the root where the anchor's body is skipped
            ev = geom.enable_matrix(chains, P, rig, rest_W, radius=self.rad, use_masks=use_masks, anchor_free=v)
            rows = af == v
            for kind, E in ev.items():
                if kind not in enable:
                    enable[kind] = E if rows.all() else np.ones_like(E)
                if not rows.all():
                    enable[kind][rows] = E[rows]
        self.enable = enable
        self.enable_u = np.concatenate([enable[k] for k in geom.KINDS if k in enable], axis=1) if enable else \
            np.zeros((N, 0), bool)
        self.labels = []
        for kind in geom.KINDS:
            for k in range(P[kind]["n"]):
                m = P[kind]["model"][k]
                bone = rig["bodies"][m]["bone"] if m is not None else None
                self.labels.append(P[kind]["tag"][k] if m is None else f"{P[kind]['tag'][k]}:{bone}")
        self.labels.append("floor")
        self.anchor_pos = self.src_pos[:, self.a_src]
        self.anchor_rot = geom.quat_to_mat(self.src_quat[:, self.a_src].reshape(-1, 4)).reshape(F, N, 3, 3)
        # ---- lateral coupling of sheet-like families: particles of the same row of neighbouring chains are tied
        lat, latc = get("lateral"), get("lateral_collide")
        unset_lat = np.array([(user.get(f) or {}).get("lateral") is None for f in fam], bool)
        lat = np.where(tied & unset_lat, TIE_LATERAL, lat)
        self.chain_lists = []
        for r in self.roots:
            b = [int(r)]
            while self.child[b[-1]] >= 0:
                b.append(int(self.child[b[-1]]))
            self.chain_lists.append(b)
        self.chain_of = np.zeros(N, int)
        for c, b in enumerate(self.chain_lists):
            self.chain_of[b] = c
        ids = np.where(np.array([lat[b[0]] > 0 and not tied_row[c] for c, b in enumerate(self.chain_lists)], bool))[0]
        fam_code = {f: i for i, f in enumerate(sorted(set(self.family)))}
        pairs = ring_neighbours(self.head[[self.chain_lists[c][0] for c in ids]],
                                self.end[[self.chain_lists[c][-1] for c in ids]],
                                [fam_code[self.family[self.chain_lists[c][0]]] for c in ids]) if len(ids) > 1 else []
        pairs = [(int(ids[a]), int(ids[b])) for a, b in pairs] + [p for p in self.tie_pairs
                                                                  if lat[self.chain_lists[p[0]][0]] > 0]
        la, lb = [], []
        for ca, cb in pairs:
            A, B = self.chain_lists[ca], self.chain_lists[cb]
            for i in range(min(len(A), len(B))):
                la.append(A[i])
                lb.append(B[i])
        la, lb = np.array(la, int), np.array(lb, int)
        order, self.link_runs = _edge_colours(la, lb)
        la, lb = la[order], lb[order]
        self.link_a, self.link_b = la, lb
        self.nlinks = nl = len(la)
        self.link_k = np.minimum(lat[la], lat[lb])
        self.link_mid = np.minimum(latc[la], latc[lb]) > 0
        self.link_d0 = np.linalg.norm(self.end[la] - self.end[lb], axis=1)
        self.link_rr = 0.5 * (self.rad[la] + self.rad[lb])
        self.link_own = np.repeat(np.arange(nl), len(self.samples))
        self.link_frac = np.tile(self.samples, nl)
        self.link_enable = {}                       # a link's midpoints skip what either chain skips, and rest overlaps
        if nl and enable:
            Hr, Pr = 0.5 * (self.head[la] + self.head[lb]), 0.5 * (self.end[la] + self.end[lb])
            Xr = Hr[self.link_own] + self.link_frac[:, None] * (Pr[self.link_own] - Hr[self.link_own])
            pen_rest = geom.penetration(Xr, self.link_rr[self.link_own], geom.world(P, self.rest_R, self.rest_p), None)
            for kind, E in enable.items():
                E = E[la] & E[lb]
                for k in range(P[kind]["n"]):
                    if P[kind]["model"][k] is not None:
                        E[(pen_rest[kind][0][:, k] > 0).reshape(nl, -1).any(1), k] = False
                self.link_enable[kind] = E
        self.link_enable_u = np.concatenate([self.link_enable[k] for k in geom.KINDS if k in self.link_enable], axis=1) \
            if self.link_enable else np.zeros((nl, 0), bool)
        # ---- shear ties of tied sheets: each particle of two linked chains to the particle one row up in the other
        # chain, the first row to the other chain's root head (its row of the per-root kinematics: its chain index)
        shr = get("shear")
        sa, sb, ha, hc = [], [], [], []
        for ca, cb in pairs:
            for X, Y, cy in ((self.chain_lists[ca], self.chain_lists[cb], cb),
                             (self.chain_lists[cb], self.chain_lists[ca], ca)):
                for i in range(min(len(X), len(Y))):
                    if min(shr[X[i]], shr[Y[max(i - 1, 0)]]) <= 0.0:
                        continue
                    if i:
                        sa.append(X[i])
                        sb.append(Y[i - 1])
                    else:
                        ha.append(X[0])
                        hc.append(cy)
        sa, sb, ha, hc = (np.array(v, int) for v in (sa, sb, ha, hc))
        order, self.shear_runs = _edge_colours(sa, sb)
        self.shear_a, self.shear_b = sa[order], sb[order]
        self.shear_k = np.minimum(shr[self.shear_a], shr[self.shear_b])
        self.shear_d0 = np.linalg.norm(self.end[self.shear_a] - self.end[self.shear_b], axis=1)
        order, self.shear_hruns = _edge_colours(ha, -1 - np.arange(len(ha)))      # a colour moves a particle once
        self.shear_ha, self.shear_hc = ha[order], hc[order]
        hroot = np.array([self.chain_lists[c][0] for c in self.shear_hc], int)
        self.shear_hk = np.minimum(shr[self.shear_ha], shr[hroot])
        self.shear_hd0 = np.linalg.norm(self.end[self.shear_ha] - self.head[hroot], axis=1)
        self.nshear = len(self.shear_a) + len(self.shear_ha)

    def block(self, ks, taus, ts, settle=False):
        """Kinematics at substeps (frame ks[i] + taus[i], clock ts[i] s). settle: pose held, the air taken in the
        carrier's frame (the characters ride along: the carrier is at rest there)."""
        ks, taus, ts = np.asarray(ks, int), np.asarray(taus, float), np.asarray(ts, float)
        R, S = len(ks), self.S
        k1 = np.minimum(ks + 1, self.F - 1)
        w1 = taus[:, None, None]
        q = self.src_quat[ks] * (1 - w1) + self.src_quat[k1] * w1
        q = q / np.linalg.norm(q, axis=2, keepdims=True)
        Rs = geom.quat_to_mat(q.reshape(-1, 4)).reshape(R, S, 3, 3)
        ps = self.src_pos[ks] * (1 - w1) + self.src_pos[k1] * w1
        b = _Block()
        b.R = R
        Ra = Rs[:, self.a_root]
        b.H0 = ps[:, self.a_root] + np.einsum("rkij,kj->rki", Ra, self.root_local)
        b.Da = Ra @ self.rest_root_T[None]
        b.W = _world_rows(self.P, Rs, ps)
        b.wind = self.wind
        b.g = np.interp(np.minimum(ks + taus, self.F - 1), np.arange(self.F), self.gscale)   # gravity's share
        if self.wind is not None:
            b.wmean, b.wdisp, b.wt, b.wcar = (self.wind.mean_at(ts), self.wind.displacement_at(ts), ts,
                                              self.wind.carrier_at(ts))
            if settle:
                b.wmean, b.wcar = b.wmean - b.wcar, np.zeros_like(b.wcar)
        return b

    def initial_state(self):
        """The rest shape carried rigidly by each chain's anchor on the first frame: bone frames D and particles x."""
        b = self.block([0], [0.0], [0.0])
        H0, Da = b.H0[0], b.Da[0]
        D, x = np.zeros((self.N, 3, 3)), np.zeros((self.N, 3))
        for lv, I in enumerate(self.levels):
            D[I] = Da[self.rpos[I]] if lv == 0 else D[self.par[I]]
            x[I] = (H0[self.rpos[I]] if lv == 0 else x[self.par[I]]) + np.einsum("kij,kj->ki", D[I], self.seg[I])
        return D, x


# ---------------------------------------------------------------- numpy engine: whole chains at once, level by level
class _NumpyEngine:
    name = "numpy"
    STATE = ("x", "v", "tgt", "tgt_prev", "D", "prev")  # what carries from one substep to the next (a loop's seed)

    def __init__(self, M, out):
        self.M, self.out = M, out
        self.xs, self.Ds, self.order = out.xs, out.Ds, np.arange(M.N)            # recorded frames, in this bone order
        self.dep, self.who = out.dep, out.who
        self.D, self.x = M.initial_state()
        self.v = np.zeros((M.N, 3))
        self.tgt, self.tgt_prev = self.x.copy(), self.x.copy()
        b = M.block([0], [0.0], [0.0])                  # where the anchors were on the last substep: the first frame
        self.prev = (b.H0[0], b.Da[0])

    def shape_pass(self, p, H0, Da, pull, bend=False):
        """Root to tip: each segment's rest-shape target (its rest direction carried by the parent's current frame),
        optionally pulled toward (bending stiffness) or turned back within bend_max of it (bend: the rest of the strand
        goes along, so every length stays exact), and the bone's frame D from its current direction."""
        M, D, tgt = self.M, self.D, self.tgt
        shift = np.zeros_like(p) if bend else None      # how far each particle's ancestors were turned back
        for lv, I in enumerate(M.levels):
            if bend and lv:
                shift[I] = shift[M.par[I]]
                p[I] += shift[I]
            head, Dp = (H0[M.rpos[I]], Da[M.rpos[I]]) if lv == 0 else (p[M.par[I]], D[M.par[I]])
            t = np.einsum("kij,kj->ki", Dp, M.d0[I])
            tgt[I] = head + M.L[I, None] * t
            if pull:
                p[I] += M.alpha[I, None] * (tgt[I] - p[I])
            dv = p[I] - head
            n = np.maximum(np.linalg.norm(dv, axis=1), 1e-12)
            u = dv / n[:, None]
            if bend:
                moved = _cone(u, t, M.bend_cos[I])
                if moved.any():
                    J = I[moved]
                    new = head[moved] + u[moved] * n[moved, None]
                    shift[J] += new - p[J]
                    p[J] = new
            D[I] = Dp @ geom.min_rot(M.d0[I], np.einsum("kji,kj->ki", Dp, u))

    def carry(self, H0, Da, H0p, Dap):
        """Carry the strands along by the share M.carry of their anchors' move since the last substep (from H0p, Dap):
        positions and rest-shape targets turn about each chain's root and shift with it, velocities turn. They feel only
        the rest."""
        M = self.M
        B = np.where(M.carry > 0)[0]
        rows = M.row[B]
        Rf = _turn_share(Da @ np.transpose(Dap, (0, 2, 1)), M.carry_root)[rows]
        o = H0p[rows]
        shift = o + (M.carry_root[:, None] * (H0 - H0p))[rows]
        self.x[B] = shift + np.einsum("nij,nj->ni", Rf, self.x[B] - o)
        self.tgt_prev[B] = shift + np.einsum("nij,nj->ni", Rf, self.tgt_prev[B] - o)
        self.v[B] = np.einsum("nij,nj->ni", Rf, self.v[B])

    def relax(self, p, H0):
        """Segment lengths (position-based distance constraints, Gauss-Seidel root to tip; both ends move unless one is
        a root): corrections travel along the strand over the iterations, so a tip keeps its inertia instead of being
        yanked into place the moment the root moves."""
        M = self.M
        for lv, I in enumerate(M.levels):
            head = H0[M.rpos[I]] if lv == 0 else p[M.par[I]]
            dv = p[I] - head
            n = np.maximum(np.linalg.norm(dv, axis=1), 1e-12)
            c = dv * ((n - M.L[I]) / n)[:, None]
            if lv == 0:
                p[I] -= c
            else:
                p[I] -= 0.5 * c
                p[M.par[I]] += 0.5 * c

    def project(self, p, H0):
        """Exact segment lengths, follow the leader (root to tip, only the child moves): each particle goes to the
        right distance from its parent along the line to where it was. Returns the moves (N, 3)."""
        M = self.M
        corr = np.empty_like(p)
        for lv, I in enumerate(M.levels):
            head = H0[M.rpos[I]] if lv == 0 else p[M.par[I]]
            dv = p[I] - head
            new = head + dv * (M.L[I] / np.maximum(np.linalg.norm(dv, axis=1), 1e-12))[:, None]
            corr[I] = new - p[I]
            p[I] = new
        return corr

    def heads(self, p, H0):
        """(N, 3) where every segment starts: its chain's world head, or its parent's particle."""
        M = self.M
        H = np.empty_like(p)
        H[M.roots] = H0
        H[M.has_par] = p[M.par[M.has_par]]
        return H

    def points(self, p, H0):
        M = self.M
        H = self.heads(p, H0)
        return H[M.own] + M.frac[:, None] * (p[M.own] - H[M.own])

    def union_push(self, X, rr, own, frac, enable, n, W):
        """The collision push of n segments from their sample points X (n * samples, 3) of radius rr against the union
        of all enabled shapes (own: the segment of each point, enable: per kind (segments, shapes)). Pushes use a smooth
        union (log-sum-exp soft minimum of the signed distances, k = SMOOTH): its normal is a continuous blend, so a
        lock lying in the crease between overlapping body capsules settles instead of being bounced from one capsule
        into the other. Returns the push (n, 3) of the hardest-pushed sample and whether it touches."""
        M = self.M
        Ss, Ns = [], []
        for kind, (pen, nrm_k) in geom.penetration(X, rr, W, M.floor_z).items():
            if kind in enable:
                pen = np.where(enable[kind][own], pen, -1.0)
            Ss.append(-pen)
            Ns.append(nrm_k)
        if not Ss:
            return np.zeros((n, 3)), np.zeros(n, bool)
        S, Nn = np.concatenate(Ss, 1), np.concatenate(Ns, 1)
        smin = S.min(1)
        e = np.exp(-(S - smin[:, None]) / SMOOTH)
        soft = smin - SMOOTH * np.log(e.sum(1))
        nrm = np.einsum("mk,mkj->mj", e, Nn)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
        best = np.maximum(-soft, 0.0)
        lever = np.minimum(1.0 / frac, LEVER_CAP)                                   # points near the root: capped lever
        push = (nrm * (best * lever)[:, None]).reshape(n, len(M.samples), 3)
        mag = np.linalg.norm(push, axis=2)
        j = np.argmax(mag, axis=1)
        m = mag[np.arange(n), j]
        return push[np.arange(n), j] * (np.minimum(m, PUSH_CAP) / np.maximum(m, 1e-12))[:, None], m > CONTACT_EPS

    def collide(self, p, H0, W):
        """Points along every segment against the union of all enabled shapes (union_push)."""
        M = self.M
        return self.union_push(self.points(p, H0), M.rr, M.own, M.frac, M.enable, M.N, W)

    def lateral(self, p):
        """Distance constraints between the linked particles of neighbouring chains (stiffness link_k: the share of the
        error removed per call), Gauss-Seidel over the colour classes."""
        M = self.M
        for s, e in M.link_runs:
            a, b = M.link_a[s:e], M.link_b[s:e]
            dv = p[b] - p[a]
            dist = np.linalg.norm(dv, axis=1)
            f = (0.5 * M.link_k[s:e] * (dist - M.link_d0[s:e]) / np.maximum(dist, 1e-12))[:, None]
            p[a] += dv * f
            p[b] -= dv * f

    def shear(self, p, H0):
        """Shear ties of tied sheets, Gauss-Seidel over the colour classes: each tied particle held at its rest distance
        from the particle one row up in a neighbouring chain (sharing the move), the first row from the neighbour's root
        head (which rides the anchor: the particle alone moves)."""
        M = self.M
        for s, e in M.shear_runs:
            a, b = M.shear_a[s:e], M.shear_b[s:e]
            dv = p[b] - p[a]
            dist = np.linalg.norm(dv, axis=1)
            f = (0.5 * M.shear_k[s:e] * (dist - M.shear_d0[s:e]) / np.maximum(dist, 1e-12))[:, None]
            p[a] += dv * f
            p[b] -= dv * f
        for s, e in M.shear_hruns:
            a = M.shear_ha[s:e]
            dv = H0[M.shear_hc[s:e]] - p[a]
            dist = np.linalg.norm(dv, axis=1)
            p[a] += dv * (M.shear_hk[s:e] * (dist - M.shear_hd0[s:e]) / np.maximum(dist, 1e-12))[:, None]

    def link_points(self, p, H0):
        """Sample points of the cloth between linked chains: the segments joining the midpoints of both heads and of
        both particles, sampled like a chain's own segments."""
        M = self.M
        H = self.heads(p, H0)
        Hm = 0.5 * (H[M.link_a] + H[M.link_b])
        Pm = 0.5 * (p[M.link_a] + p[M.link_b])
        return Hm[M.link_own] + M.link_frac[:, None] * (Pm[M.link_own] - Hm[M.link_own])

    def collide_links(self, p, H0, W):
        """The cloth midpoints of the links against the shapes: the push (nlinks, 3) each pair of particles shares."""
        M = self.M
        push, c = self.union_push(self.link_points(p, H0), M.link_rr[M.link_own], M.link_own, M.link_frac,
                                  M.link_enable, M.nlinks, W)
        push[~M.link_mid] = 0.0
        return push, c & M.link_mid

    def substep(self, blk, r, decay):
        M, dt = self.M, self.M.dt
        H0, Da, W = blk.H0[r], blk.Da[r], _world_row(blk.W, r)
        H0p, Dap = self.prev
        self.prev = (H0, Da)
        before = self.tgt_prev.copy()                   # the targets where they were, before any carry
        if M.carries:
            self.carry(H0, Da, H0p, Dap)
        if blk.wind is not None:
            u = blk.wmean[r] + blk.wind.fluctuation(self.x, blk.wdisp[r], blk.wt[r])
            v = self.v * decay[:, None] + u * M.wgain[:, None]
        else:
            v = self.v * decay[:, None]
        p = self.x + v * dt + GRAVITY * dt * dt * blk.g[r]
        self.shape_pass(p, H0, Da, True)
        contact = np.zeros(M.N, bool)
        pushed = np.zeros_like(p)
        for _ in range(ITERS):                          # lengths, lateral and shear ties, collisions
            for _ in range(M.sweeps):
                self.relax(p, H0)
            if M.nlinks:
                self.lateral(p)
            if M.nshear:
                self.shear(p, H0)
            push, c = self.collide(p, H0, W)
            contact |= c
            p += push
            pushed += push
            if M.nlinks and M.link_mid.any():           # the cloth between chains is pushed out by its two particles
                push, c = self.collide_links(p, H0, W)
                for ends in (M.link_a, M.link_b):
                    np.add.at(p, ends, push)
                    np.add.at(pushed, ends, push)
                    contact[ends[c]] = True
        corr = self.project(p, H0)                      # exact lengths: the bones keyed from these frames render this
        self.shape_pass(p, H0, Da, False, M.bends)      # final frames and targets from the settled positions
        vn = (p - self.x) / dt
        if M.ftl:                                       # dynamic FTL: a child's move pulls its parent
            has = M.child >= 0
            vn[has] -= M.ftl * corr[M.child[has]] / dt
        vp = pushed / dt                                # depenetration moves a lock but may not launch it: a body or
        m = np.linalg.norm(vp, axis=1)                  # prop can push hair along at up to PUSH_SPEED, a squeeze
        vn -= vp * (1.0 - np.minimum(1.0, PUSH_SPEED / np.maximum(m, 1e-12)))[:, None]   # cannot fling it
        vt = (self.tgt - self.tgt_prev) / dt
        turn = (Da @ np.transpose(Dap, (0, 2, 1)))[M.row]   # the targets riding rigidly with their anchors
        rigid = (H0[M.row] + np.einsum("nij,nj->ni", turn, before - H0p[M.row]) - self.tgt_prev) / dt
        d = vt - rigid
        vt = rigid + d * np.minimum(1.0, TARGET_SPEED / np.maximum(np.linalg.norm(d, axis=1), 1e-12))[:, None]
        vn = vt + (vn - vt) * M.sdecay[:, None]
        rel = np.linalg.norm(vn - vt, axis=1)           # safety net for impossible configurations: never faster than
        cap = MAX_SPEED if blk.wind is None else MAX_SPEED + np.linalg.norm(u - blk.wcar[r], axis=1)
        vn = vt + (vn - vt) * np.minimum(1.0, cap / np.maximum(rel, 1e-12))[:, None]   # MAX_SPEED vs the head
        self.tgt_prev = self.tgt.copy()
        if blk.wind is None:
            vn[contact] *= M.stick[contact, None]
        else:                                           # friction slows a lock against the carrier, not the ground
            vn[contact] = blk.wcar[r] + (vn[contact] - blk.wcar[r]) * M.stick[contact, None]
        self.v, self.x = vn, p

    def settle(self, blk, steps):
        for _ in range(steps):
            self.substep(blk, 0, self.M.heavy)

    def start(self, v0):
        """Leave the settle (done in the carrier's frame): the strands move on with the carrier's velocity v0."""
        self.v += v0

    def record(self, f, blk, r):
        M, out = self.M, self.out
        W = _world_row(blk.W, r)
        X = self.points(self.x, blk.H0[r])
        pen, sid = geom.measure(X, M.rr, W, M.floor_z, M.P, M.enable, M.own)
        per, who = pen.reshape(M.N, -1), sid.reshape(M.N, -1)
        c = np.argmax(per, 1)
        out.dep[f], out.who[f] = per[np.arange(M.N), c], who[np.arange(M.N), c]
        out.xs[f], out.Ds[f] = self.x, self.D
        if M.nlinks:                                    # the cloth between chains counts for its first particle
            pen, sid = geom.measure(self.link_points(self.x, blk.H0[r]), M.link_rr[M.link_own], W, M.floor_z, M.P,
                                    M.link_enable, M.link_own)
            per, who = pen.reshape(M.nlinks, -1), sid.reshape(M.nlinks, -1)
            c = np.argmax(per, 1)
            deep, which = per[np.arange(M.nlinks), c], who[np.arange(M.nlinks), c]
            for k in range(M.nlinks):
                if deep[k] > out.dep[f, M.link_a[k]]:
                    out.dep[f, M.link_a[k]], out.who[f, M.link_a[k]] = deep[k], which[k]

    def run(self, blk, f_first):
        """The substeps of blk (M.substeps per frame); the last of each frame is recorded as f_first, f_first + 1..."""
        M = self.M
        for r in range(blk.R):
            self.substep(blk, r, M.decay)
            if (r + 1) % M.substeps == 0:
                self.record(f_first + r // M.substeps, blk, r)

    def finish(self):
        pass

    def close(self):
        pass


# ---------------------------------------------------------------- numba kernels: one chain at a time, all substeps
# Chains never touch each other (only the read-only shapes), so a kernel advances any set of chains independently and
# threads split them. Per pair the maths is geom.penetration's; shapes too far to matter (REACH) are skipped.
if HAVE_NUMBA:
    _jit = njit(cache=True, nogil=True, error_model="numpy")

    @_jit
    def _nb_dist(kind, k, x, y, z, r, sc, sb, sm, sk):
        """(S, nx, ny, nz): signed distance S = -penetration of a particle (centre x y z, radius r) to shape k of `kind`
        (0 sphere 1 capsule 2 box 3 cylinder) and the world direction to push it out (geom.penetration, one pair)."""
        if kind == 0:
            dx, dy, dz = x - sc[k, 0], y - sc[k, 1], z - sc[k, 2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            den = max(dist, 1e-9)
            return -(sk[k, 0] + r - dist), dx / den, dy / den, dz / den
        if kind == 1:
            ax, ay, az = sc[k, 0], sc[k, 1], sc[k, 2]
            abx, aby, abz = sb[k, 0] - ax, sb[k, 1] - ay, sb[k, 2] - az
            t = ((x - ax) * abx + (y - ay) * aby + (z - az) * abz) / max(abx * abx + aby * aby + abz * abz, 1e-12)
            t = min(max(t, 0.0), 1.0)
            dx, dy, dz = x - (ax + t * abx), y - (ay + t * aby), z - (az + t * abz)
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            den = max(dist, 1e-9)
            return -(sk[k, 0] + r - dist), dx / den, dy / den, dz / den
        dx, dy, dz = x - sc[k, 0], y - sc[k, 1], z - sc[k, 2]
        l0 = sm[k, 0, 0] * dx + sm[k, 1, 0] * dy + sm[k, 2, 0] * dz              # the point in the shape's axes
        l1 = sm[k, 0, 1] * dx + sm[k, 1, 1] * dy + sm[k, 2, 1] * dz
        l2 = sm[k, 0, 2] * dx + sm[k, 1, 2] * dy + sm[k, 2, 2] * dz
        rnd = sk[k, 4]
        clear = r + rnd
        if kind == 2:                                                              # box with rounded edges
            h0, h1, h2 = max(sk[k, 1] - rnd, 1e-6), max(sk[k, 2] - rnd, 1e-6), max(sk[k, 3] - rnd, 1e-6)
            e0, e1, e2 = l0 - min(max(l0, -h0), h0), l1 - min(max(l1, -h1), h1), l2 - min(max(l2, -h2), h2)
            dist = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
            if dist > 1e-9:
                den = max(dist, 1e-9)
                pen = clear - dist
                n0, n1, n2 = e0 / den, e1 / den, e2 / den
            else:                                                                  # inside: leave by the nearest face
                g0, g1, g2 = h0 - abs(l0), h1 - abs(l1), h2 - abs(l2)
                ax, gm, lv = 0, g0, l0
                if g1 < gm:
                    ax, gm, lv = 1, g1, l1
                if g2 < gm:
                    ax, gm, lv = 2, g2, l2
                sg = -1.0 if lv < 0 else 1.0
                pen = gm + clear
                n0, n1, n2 = (sg if ax == 0 else 0.0), (sg if ax == 1 else 0.0), (sg if ax == 2 else 0.0)
        else:                                                                      # cylinder (axis z) with rounded rims
            rc, hh = max(sk[k, 0] - rnd, 1e-6), max(sk[k, 1] - rnd, 1e-6)
            rad = np.sqrt(l0 * l0 + l1 * l1)
            den = max(rad, 1e-9)
            rx, ry = l0 / den, l1 / den
            qr = min(rad, rc)
            e0, e1, e2 = l0 - rx * qr, l1 - ry * qr, l2 - min(max(l2, -hh), hh)
            dist = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
            if dist > 1e-9:
                den = max(dist, 1e-9)
                pen = clear - dist
                n0, n1, n2 = e0 / den, e1 / den, e2 / den
            else:
                side_gap, top_gap = rc - rad, hh - abs(l2)
                pen = min(side_gap, top_gap) + clear
                if side_gap < top_gap:
                    n0, n1, n2 = rx, ry, 0.0
                else:
                    n0, n1, n2 = 0.0, 0.0, (1.0 if l2 >= 0 else -1.0)
        return (-pen, sm[k, 0, 0] * n0 + sm[k, 0, 1] * n1 + sm[k, 0, 2] * n2,
                sm[k, 1, 0] * n0 + sm[k, 1, 1] * n1 + sm[k, 1, 2] * n2,
                sm[k, 2, 0] * n0 + sm[k, 2, 1] * n1 + sm[k, 2, 2] * n2)

    @_jit
    def _nb_gather(hx, hy, hz, px, py, pz, r, en, bsc, bsr, cand, cut, tnear):
        """Enabled shapes whose bounding sphere comes within `cut` of the segment head -> p (grown by the radius r) go
        to cand; returns how many, and how many of those come within `tnear`."""
        mx, my, mz = 0.5 * (hx + px), 0.5 * (hy + py), 0.5 * (hz + pz)
        hl = 0.5 * np.sqrt((px - hx) ** 2 + (py - hy) ** 2 + (pz - hz) ** 2)
        n, near = 0, 0
        for k in range(en.shape[0]):
            if en[k]:
                dx, dy, dz = mx - bsc[k, 0], my - bsc[k, 1], mz - bsc[k, 2]
                lb = np.sqrt(dx * dx + dy * dy + dz * dz) - bsr[k] - hl - r
                if lb <= cut:
                    cand[n] = k
                    n += 1
                    if lb <= tnear:
                        near += 1
        return n, near

    @_jit
    def _nb_eval(x, y, z, r, cand, ncand, sc, sb, sm, skind, sk, floor_z, has_floor, Sb, Nb):
        """Signed distances and normals of one point to the candidates (+ the floor) into Sb Nb; returns how many, the
        smallest distance and the id of its shape (the floor is id K)."""
        n, smin, imin = 0, 1e300, -1
        for ci in range(ncand):
            k = cand[ci]
            s, nx, ny, nz = _nb_dist(skind[k], k, x, y, z, r, sc, sb, sm, sk)
            Sb[n], Nb[n, 0], Nb[n, 1], Nb[n, 2] = s, nx, ny, nz
            n += 1
            if s < smin:
                smin, imin = s, k
        if has_floor:
            s = -(floor_z + r - z)
            Sb[n], Nb[n, 0], Nb[n, 1], Nb[n, 2] = s, 0.0, 0.0, 1.0
            n += 1
            if s < smin:
                smin, imin = s, skind.shape[0]
        return n, smin, imin

    @_jit
    def _nb_push(hx, hy, hz, px, py, pz, r, cand, ncand, sc, sb, sm, skind, sk, floor_z, has_floor, samp, Sb, Nb):
        """The collision push of one segment (head -> p): of its sample points the one pushed hardest, by the smooth
        union of the shapes (the numpy engine's `collide` for one bone). Returns (dx, dy, dz, touching)."""
        best, bx, by, bz = -1.0, 0.0, 0.0, 0.0
        for s in range(samp.shape[0]):
            f = samp[s]
            x, y, z = hx + f * (px - hx), hy + f * (py - hy), hz + f * (pz - hz)
            n, smin, imin = _nb_eval(x, y, z, r, cand, ncand, sc, sb, sm, skind, sk, floor_z, has_floor, Sb, Nb)
            vx, vy, vz = 0.0, 0.0, 0.0
            if n > 0:
                se, nx, ny, nz = 0.0, 0.0, 0.0, 0.0
                for i in range(n):
                    d = Sb[i] - smin
                    if d < 36.0 * SMOOTH:                       # e^-36 vanishes next to the nearest shape's weight 1
                        e = np.exp(-d / SMOOTH)
                        se += e
                        nx, ny, nz = nx + e * Nb[i, 0], ny + e * Nb[i, 1], nz + e * Nb[i, 2]
                soft = smin - SMOOTH * np.log(se)
                nn = max(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
                lev = max(-soft, 0.0) * min(1.0 / f, LEVER_CAP)
                vx, vy, vz = nx / nn * lev, ny / nn * lev, nz / nn * lev
            mag = np.sqrt(vx * vx + vy * vy + vz * vz)
            if mag > best:
                best, bx, by, bz = mag, vx, vy, vz
        sc_ = min(best, PUSH_CAP) / max(best, 1e-12)
        return bx * sc_, by * sc_, bz * sc_, best > CONTACT_EPS

    @_jit
    def _nb_measure(hx, hy, hz, px, py, pz, r, cand, ncand, sc, sb, sm, skind, sk, floor_z, has_floor, samp, Sb, Nb):
        """Deepest penetration (m, > 0 inside; -1e300 if no shape is near) of a segment's points and its shape id."""
        best, who = -1e300, -1
        for s in range(samp.shape[0]):
            f = samp[s]
            x, y, z = hx + f * (px - hx), hy + f * (py - hy), hz + f * (pz - hz)
            n, smin, imin = _nb_eval(x, y, z, r, cand, ncand, sc, sb, sm, skind, sk, floor_z, has_floor, Sb, Nb)
            if n > 0 and -smin > best:
                best, who = -smin, imin
        return best, who

    @_jit
    def _nb_min_rot_mul(Dp, a0, a1, a2, b0, b1, b2, out):
        """out = Dp @ R where R is geom.min_rot's rotation taking unit vector a to the direction b (made unit here, as
        there: see it)."""
        bn = max(np.sqrt(b0 * b0 + b1 * b1 + b2 * b2), 1e-12)
        b0, b1, b2 = b0 / bn, b1 / bn, b2 / bn
        vx, vy, vz = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        c = a0 * b0 + a1 * b1 + a2 * b2
        R = np.empty((3, 3))
        if c < -0.99999:                                  # opposite: half turn about any axis perpendicular to a
            ex, ey = (1.0, 0.0) if abs(a0) < 0.9 else (0.0, 1.0)
            kx, ky, kz = a1 * 0.0 - a2 * ey, a2 * ex - a0 * 0.0, a0 * ey - a1 * ex
            kn = np.sqrt(kx * kx + ky * ky + kz * kz)
            kx, ky, kz = kx / kn, ky / kn, kz / kn
            ax = (kx, ky, kz)
            for i in range(3):
                for j in range(3):
                    R[i, j] = 2.0 * ax[i] * ax[j] - (1.0 if i == j else 0.0)
        else:
            K = np.zeros((3, 3))
            K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -vz, vy, vz, -vx, -vy, vx
            s = 1.0 / max(1.0 + c, 1e-9)
            for i in range(3):
                for j in range(3):
                    R[i, j] = ((1.0 if i == j else 0.0) + K[i, j]) + (K[i, 0] * K[0, j] + K[i, 1] * K[1, j] +
                                                                       K[i, 2] * K[2, j]) * s
        for i in range(3):
            for j in range(3):
                out[i, j] = Dp[i, 0] * R[0, j] + Dp[i, 1] * R[1, j] + Dp[i, 2] * R[2, j]

    @_jit
    def _nb_shape_pass(n, H0r, Dar, p, D, tgt, Lc, d0, alpha, pull, bend, bcos):
        """Root to tip: each segment's rest-shape target, optionally pulled toward or turned back within bend_max of it
        (bend, bcos the cone's cosines: the rest of the strand goes along), and the bone frame D (the numpy engine's
        shape_pass for one chain)."""
        sx, sy, sz = 0.0, 0.0, 0.0                        # how far the segments above were turned back
        for j in range(n):
            if j == 0:
                hx, hy, hz = H0r[0], H0r[1], H0r[2]
                Dp = Dar
            else:
                if bend:
                    p[j, 0] += sx
                    p[j, 1] += sy
                    p[j, 2] += sz
                hx, hy, hz = p[j - 1, 0], p[j - 1, 1], p[j - 1, 2]
                Dp = D[j - 1]
            a0, a1, a2 = d0[j, 0], d0[j, 1], d0[j, 2]
            t0 = Dp[0, 0] * a0 + Dp[0, 1] * a1 + Dp[0, 2] * a2
            t1 = Dp[1, 0] * a0 + Dp[1, 1] * a1 + Dp[1, 2] * a2
            t2 = Dp[2, 0] * a0 + Dp[2, 1] * a1 + Dp[2, 2] * a2
            tx, ty, tz = hx + Lc[j] * t0, hy + Lc[j] * t1, hz + Lc[j] * t2
            tgt[j, 0], tgt[j, 1], tgt[j, 2] = tx, ty, tz
            if pull:
                p[j, 0] += alpha[j] * (tx - p[j, 0])
                p[j, 1] += alpha[j] * (ty - p[j, 1])
                p[j, 2] += alpha[j] * (tz - p[j, 2])
            dx, dy, dz = p[j, 0] - hx, p[j, 1] - hy, p[j, 2] - hz
            nn = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            u0, u1, u2 = dx / nn, dy / nn, dz / nn
            if bend:
                cm = bcos[j]
                c = u0 * t0 + u1 * t1 + u2 * t2
                if cm > -1.0 and c < cm:                  # outside the cone: turn it back onto its rim
                    w0, w1, w2 = u0 - c * t0, u1 - c * t1, u2 - c * t2
                    wn = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                    if wn < 1e-9:                         # turned right round: bend toward any side
                        if abs(t2) < 0.9:
                            w0, w1, w2 = t1, -t0, 0.0
                        else:
                            w0, w1, w2 = 0.0, t2, -t1
                        wn = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                    f = np.sqrt(1.0 - cm * cm) / wn
                    u0, u1, u2 = cm * t0 + f * w0, cm * t1 + f * w1, cm * t2 + f * w2
                    nx, ny, nz = hx + u0 * nn, hy + u1 * nn, hz + u2 * nn
                    sx, sy, sz = sx + (nx - p[j, 0]), sy + (ny - p[j, 1]), sz + (nz - p[j, 2])
                    p[j, 0], p[j, 1], p[j, 2] = nx, ny, nz
            _nb_min_rot_mul(Dp, a0, a1, a2, Dp[0, 0] * u0 + Dp[1, 0] * u1 + Dp[2, 0] * u2,
                            Dp[0, 1] * u0 + Dp[1, 1] * u1 + Dp[2, 1] * u2,
                            Dp[0, 2] * u0 + Dp[1, 2] * u1 + Dp[2, 2] * u2,
                            D[j])

    @_jit
    def _nb_turn_share(R, s, out):
        """out = R turned by the share s of its angle about the same axis (the numpy _turn_share for one rotation)."""
        vx, vy, vz = 0.5 * (R[2, 1] - R[1, 2]), 0.5 * (R[0, 2] - R[2, 0]), 0.5 * (R[1, 0] - R[0, 1])
        sn = np.sqrt(vx * vx + vy * vy + vz * vz)
        a = s * np.arctan2(sn, 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0))
        k = max(sn, 1e-300)
        kx, ky, kz = vx / k, vy / k, vz / k
        K = np.zeros((3, 3))
        K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -kz, ky, kz, -kx, -ky, kx
        sa, ca = np.sin(a), 1.0 - np.cos(a)
        for i in range(3):
            for j in range(3):
                out[i, j] = (1.0 if i == j else 0.0) + sa * K[i, j] + ca * (K[i, 0] * K[0, j] + K[i, 1] * K[1, j] +
                                                                            K[i, 2] * K[2, j])

    @_jit
    def _nb_carry(j0, j1, s, hp, dp, h, d, x, v, tgt_prev):
        """One chain (bones j0..j1-1): carried along by the share s of its anchor's move from (hp, dp) to (h, d), its
        root and frame on the last substep and on this one (the numpy engine's carry)."""
        dR = np.empty((3, 3))
        for i in range(3):
            for k in range(3):
                dR[i, k] = d[i, 0] * dp[k, 0] + d[i, 1] * dp[k, 1] + d[i, 2] * dp[k, 2]
        Rf = np.empty((3, 3))
        _nb_turn_share(dR, s, Rf)
        sx, sy, sz = hp[0] + s * (h[0] - hp[0]), hp[1] + s * (h[1] - hp[1]), hp[2] + s * (h[2] - hp[2])
        for j in range(j0, j1):
            yx, yy, yz = x[j, 0] - hp[0], x[j, 1] - hp[1], x[j, 2] - hp[2]
            x[j, 0] = sx + (Rf[0, 0] * yx + Rf[0, 1] * yy + Rf[0, 2] * yz)
            x[j, 1] = sy + (Rf[1, 0] * yx + Rf[1, 1] * yy + Rf[1, 2] * yz)
            x[j, 2] = sz + (Rf[2, 0] * yx + Rf[2, 1] * yy + Rf[2, 2] * yz)
            yx, yy, yz = tgt_prev[j, 0] - hp[0], tgt_prev[j, 1] - hp[1], tgt_prev[j, 2] - hp[2]
            tgt_prev[j, 0] = sx + (Rf[0, 0] * yx + Rf[0, 1] * yy + Rf[0, 2] * yz)
            tgt_prev[j, 1] = sy + (Rf[1, 0] * yx + Rf[1, 1] * yy + Rf[1, 2] * yz)
            tgt_prev[j, 2] = sz + (Rf[2, 0] * yx + Rf[2, 1] * yy + Rf[2, 2] * yz)
            yx, yy, yz = v[j, 0], v[j, 1], v[j, 2]
            v[j, 0] = Rf[0, 0] * yx + Rf[0, 1] * yy + Rf[0, 2] * yz
            v[j, 1] = Rf[1, 0] * yx + Rf[1, 1] * yy + Rf[1, 2] * yz
            v[j, 2] = Rf[2, 0] * yx + Rf[2, 1] * yy + Rf[2, 2] * yz

    @_jit
    def _nb_relax(n, H0r, p, Lc):
        """Segment lengths, Gauss-Seidel root to tip (the numpy engine's relax for one chain)."""
        for j in range(n):
            if j == 0:
                hx, hy, hz = H0r[0], H0r[1], H0r[2]
            else:
                hx, hy, hz = p[j - 1, 0], p[j - 1, 1], p[j - 1, 2]
            dx, dy, dz = p[j, 0] - hx, p[j, 1] - hy, p[j, 2] - hz
            nn = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            f = (nn - Lc[j]) / nn
            cx, cy, cz = dx * f, dy * f, dz * f
            if j == 0:
                p[j, 0] -= cx
                p[j, 1] -= cy
                p[j, 2] -= cz
            else:
                p[j, 0] -= 0.5 * cx
                p[j, 1] -= 0.5 * cy
                p[j, 2] -= 0.5 * cz
                p[j - 1, 0] += 0.5 * cx
                p[j - 1, 1] += 0.5 * cy
                p[j - 1, 2] += 0.5 * cz

    @_jit
    def _nb_project(n, H0r, p, Lc, corr):
        """Exact segment lengths, follow the leader: root to tip each particle goes to the right distance from its
        parent along the line to where it was; corr gets the moves (the numpy engine's project for one chain)."""
        for j in range(n):
            if j == 0:
                hx, hy, hz = H0r[0], H0r[1], H0r[2]
            else:
                hx, hy, hz = p[j - 1, 0], p[j - 1, 1], p[j - 1, 2]
            dx, dy, dz = p[j, 0] - hx, p[j, 1] - hy, p[j, 2] - hz
            f = Lc[j] / max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            nx, ny, nz = hx + dx * f, hy + dy * f, hz + dz * f
            corr[j, 0], corr[j, 1], corr[j, 2] = nx - p[j, 0], ny - p[j, 1], nz - p[j, 2]
            p[j, 0], p[j, 1], p[j, 2] = nx, ny, nz

    @_jit
    def _nb_air(x, y, z, r, wmean, wdisp, wt, kv, ae, ph, om, use_turb):
        """Air velocity at a point on substep row r (Wind.mean_at + Wind.fluctuation)."""
        ux, uy, uz = wmean[r, 0], wmean[r, 1], wmean[r, 2]
        if use_turb:
            for m in range(kv.shape[0]):
                a = (kv[m, 0] * (x - wdisp[r, 0]) + kv[m, 1] * (y - wdisp[r, 1]) + kv[m, 2] * (z - wdisp[r, 2]) +
                     ph[m] + om[m] * wt[r])
                cs = np.cos(a)
                ux, uy, uz = ux + ae[m, 0] * cs, uy + ae[m, 1] * cs, uz + ae[m, 2] * cs
        return ux, uy, uz

    @_jit
    def _nb_record(f, j0, n, H0r, x, Dst, rr, enable, sc, sb, sm, bsc, bsr, skind, sk, floor_z, has_floor, samp,
                   cand, Sb, Nb, xs, Ds, dep, who):
        """Store the state of a chain as frame f: particles, bone frames, deepest penetration and its shape."""
        for jj in range(n):
            j = j0 + jj
            if jj == 0:
                hx, hy, hz = H0r[0], H0r[1], H0r[2]
            else:
                hx, hy, hz = x[j - 1, 0], x[j - 1, 1], x[j - 1, 2]
            nc, _ = _nb_gather(hx, hy, hz, x[j, 0], x[j, 1], x[j, 2], rr[j], enable[j], bsc, bsr, cand, 0.0, 0.0)
            dep[f, j], who[f, j] = _nb_measure(hx, hy, hz, x[j, 0], x[j, 1], x[j, 2], rr[j], cand, nc, sc, sb, sm,
                                               skind, sk, floor_z, has_floor, samp, Sb, Nb)
            for i in range(3):
                xs[f, j, i] = x[j, i]
                for k in range(3):
                    Ds[f, j, i, k] = Dst[j, i, k]

    @_jit
    def _nb_head(j, r, H0, chain_of, is_root, q):
        """Where the segment of bone j starts: its chain's world head on substep row r, or the previous particle."""
        if is_root[j]:
            c = chain_of[j]
            return H0[r, c, 0], H0[r, c, 1], H0[r, c, 2]
        return q[j - 1, 0], q[j - 1, 1], q[j - 1, 2]

    @_jit
    def _nb_link_seg(k, r, H0, chain_of, is_root, q, la, lb):
        """The segment of link k (the numpy engine's link_points): midpoints of its two heads and its two particles."""
        a, b = la[k], lb[k]
        ax, ay, az = _nb_head(a, r, H0, chain_of, is_root, q)
        bx, by, bz = _nb_head(b, r, H0, chain_of, is_root, q)
        return (0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz), 0.5 * (q[a, 0] + q[b, 0]),
                0.5 * (q[a, 1] + q[b, 1]), 0.5 * (q[a, 2] + q[b, 2]))

    @_jit
    def _nb_lateral(la, lb, ld0, lk, p):
        """Distance constraints between linked particles, in link order (the numpy engine's lateral)."""
        for k in range(la.shape[0]):
            a, b = la[k], lb[k]
            dx, dy, dz = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1], p[b, 2] - p[a, 2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            f = 0.5 * lk[k] * (dist - ld0[k]) / max(dist, 1e-12)
            p[a, 0] += dx * f
            p[a, 1] += dy * f
            p[a, 2] += dz * f
            p[b, 0] -= dx * f
            p[b, 1] -= dy * f
            p[b, 2] -= dz * f

    @_jit
    def _nb_shear_heads(ha, hc, hd0, hk, p, H0, r):
        """Shear ties of first-row particles to a neighbouring chain's root head on substep row r, in tie order (the
        numpy engine's shear after its particle pairs, which _nb_lateral moves): the particle alone moves."""
        for k in range(ha.shape[0]):
            a, c = ha[k], hc[k]
            dx, dy, dz = H0[r, c, 0] - p[a, 0], H0[r, c, 1] - p[a, 1], H0[r, c, 2] - p[a, 2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            f = hk[k] * (dist - hd0[k]) / max(dist, 1e-12)
            p[a, 0] += dx * f
            p[a, 1] += dy * f
            p[a, 2] += dz * f

    @_jit
    def _nb_mid(r, H0, chain_of, is_root, la, lb, lrr, len_, lmid, p, pushed, cont, bsc, bsr, sc, sb, sm, skind, sk,
                floor_z, has_floor, samp, cand, Sb, Nb, cut, tpush, lpush, lhit):
        """Cloth midpoints of the links against the shapes; the push goes to both particles of a link."""
        for k in range(la.shape[0]):
            ux, uy, uz, hit = 0.0, 0.0, 0.0, False
            if lmid[k]:
                hx, hy, hz, px, py, pz = _nb_link_seg(k, r, H0, chain_of, is_root, p, la, lb)
                nc, near = _nb_gather(hx, hy, hz, px, py, pz, lrr[k], len_[k], bsc, bsr, cand, cut, tpush)
                if has_floor and min(hz, pz) - floor_z - lrr[k] <= tpush:
                    near += 1
                if near > 0:
                    ux, uy, uz, hit = _nb_push(hx, hy, hz, px, py, pz, lrr[k], cand, nc, sc, sb, sm, skind, sk, floor_z,
                                               has_floor, samp, Sb, Nb)
            lpush[k, 0], lpush[k, 1], lpush[k, 2] = ux, uy, uz
            lhit[k] = hit
        for k in range(la.shape[0]):
            a, b = la[k], lb[k]
            for i in range(3):
                p[a, i] += lpush[k, i]
                p[b, i] += lpush[k, i]
                pushed[a, i] += lpush[k, i]
                pushed[b, i] += lpush[k, i]
            if lhit[k]:
                cont[a] = True
                cont[b] = True

    @_jit
    def _nb_record_links(f, r, H0, chain_of, is_root, x, la, lb, lrr, len_, sc, sb, sm, bsc, bsr, skind, sk, floor_z,
                         has_floor, samp, cand, Sb, Nb, dep, who):
        """The cloth between linked chains counts for the first particle of each link: deepest penetration so far."""
        for k in range(la.shape[0]):
            hx, hy, hz, px, py, pz = _nb_link_seg(k, r, H0, chain_of, is_root, x, la, lb)
            nc, _ = _nb_gather(hx, hy, hz, px, py, pz, lrr[k], len_[k], bsc, bsr, cand, 0.0, 0.0)
            d, w = _nb_measure(hx, hy, hz, px, py, pz, lrr[k], cand, nc, sc, sb, sm, skind, sk, floor_z, has_floor,
                               samp, Sb, Nb)
            a = la[k]
            if d > dep[f, a]:
                dep[f, a] = d
                who[f, a] = w

    @_jit
    def _nb_pre(n, j0, r, x, v, dec, wgain, wmean, wdisp, wt, kv, ae, ph, om, use_wind, use_turb, dt, gdt2,
                pl, ubl, H0r, Dar, Dg, tg, Lg, dg, ag, pushedl, contl):
        """One chain: drag toward the air, the verlet prediction, the pull toward the rest shape."""
        for jj in range(n):
            j = j0 + jj
            if use_wind:
                ux, uy, uz = _nb_air(x[j, 0], x[j, 1], x[j, 2], r, wmean, wdisp, wt, kv, ae, ph, om, use_turb)
                ubl[jj, 0], ubl[jj, 1], ubl[jj, 2] = ux, uy, uz
                v[j, 0] = v[j, 0] * dec[j] + ux * wgain[j]
                v[j, 1] = v[j, 1] * dec[j] + uy * wgain[j]
                v[j, 2] = v[j, 2] * dec[j] + uz * wgain[j]
            else:
                v[j, 0] *= dec[j]
                v[j, 1] *= dec[j]
                v[j, 2] *= dec[j]
            pl[jj, 0] = x[j, 0] + v[j, 0] * dt
            pl[jj, 1] = x[j, 1] + v[j, 1] * dt
            pl[jj, 2] = (x[j, 2] + v[j, 2] * dt) + gdt2
        _nb_shape_pass(n, H0r, Dar, pl, Dg, tg, Lg, dg, ag, True, False, ag)       # no cone on the pull pass
        for jj in range(n):
            contl[jj] = False
            pushedl[jj, 0], pushedl[jj, 1], pushedl[jj, 2] = 0.0, 0.0, 0.0

    @_jit
    def _nb_chain_push(n, j0, H0r, pl, pushl, hitl, rr, enable, bsc, bsr, sc, sb, sm, skind, sk, floor_z, has_floor,
                       samp, cand, Sb, Nb, cut, tpush):
        """One chain: the collision push of every bone's segment (bone j0 + jj)."""
        for jj in range(n):
            j = j0 + jj
            if jj == 0:
                hx, hy, hz = H0r[0], H0r[1], H0r[2]
            else:
                hx, hy, hz = pl[jj - 1, 0], pl[jj - 1, 1], pl[jj - 1, 2]
            nc, near = _nb_gather(hx, hy, hz, pl[jj, 0], pl[jj, 1], pl[jj, 2], rr[j], enable[j], bsc, bsr, cand, cut,
                                  tpush)
            if has_floor and min(hz, pl[jj, 2]) - floor_z - rr[j] <= tpush:
                near += 1
            if near > 0:
                ux, uy, uz, hitl[jj] = _nb_push(hx, hy, hz, pl[jj, 0], pl[jj, 1], pl[jj, 2], rr[j], cand, nc, sc, sb, sm,
                                                skind, sk, floor_z, has_floor, samp, Sb, Nb)
            else:
                ux, uy, uz, hitl[jj] = 0.0, 0.0, 0.0, False
            pushl[jj, 0], pushl[jj, 1], pushl[jj, 2] = ux, uy, uz

    @_jit
    def _nb_apply(n, pl, pushl, hitl, pushedl, contl):
        """One chain: move the particles by their pushes."""
        for jj in range(n):
            if hitl[jj]:
                contl[jj] = True
            for i in range(3):
                pl[jj, i] += pushl[jj, i]
                pushedl[jj, i] += pushl[jj, i]

    @_jit
    def _nb_post(n, j0, r, x, v, pl, ubl, pushedl, contl, corrl, H0r, Dar, Dg, tg, Lg, dg, ag, tgt_prev, sdec, stick, dt,
                 ftl, use_wind, wcar, bend, bcg, H0q, Daq, bfl):
        """One chain: exact lengths, the bone frames (within bend_max of the rest shape when bend) and the new
        velocities; the particles become the state. H0q / Daq: the chain's anchor on the substep before, bfl its
        targets then (before any carry), for TARGET_SPEED."""
        _nb_project(n, H0r, pl, Lg, corrl)
        _nb_shape_pass(n, H0r, Dar, pl, Dg, tg, Lg, dg, ag, False, bend, bcg)
        T = np.empty((3, 3))                            # the anchor's turn over this substep
        for a in range(3):
            for b in range(3):
                T[a, b] = Dar[a, 0] * Daq[b, 0] + Dar[a, 1] * Daq[b, 1] + Dar[a, 2] * Daq[b, 2]
        for jj in range(n):                             # velocities
            j = j0 + jj
            vnx, vny, vnz = (pl[jj, 0] - x[j, 0]) / dt, (pl[jj, 1] - x[j, 1]) / dt, (pl[jj, 2] - x[j, 2]) / dt
            if jj + 1 < n:                              # dynamic FTL: the child's move pulls its parent
                vnx, vny, vnz = (vnx - ftl * corrl[jj + 1, 0] / dt, vny - ftl * corrl[jj + 1, 1] / dt,
                                 vnz - ftl * corrl[jj + 1, 2] / dt)
            vpx, vpy, vpz = pushedl[jj, 0] / dt, pushedl[jj, 1] / dt, pushedl[jj, 2] / dt
            fp = 1.0 - min(1.0, PUSH_SPEED / max(np.sqrt(vpx * vpx + vpy * vpy + vpz * vpz), 1e-12))
            vnx, vny, vnz = vnx - vpx * fp, vny - vpy * fp, vnz - vpz * fp
            vtx, vty, vtz = (tg[jj, 0] - tgt_prev[j, 0]) / dt, (tg[jj, 1] - tgt_prev[j, 1]) / dt, \
                (tg[jj, 2] - tgt_prev[j, 2]) / dt
            ox, oy, oz = bfl[jj, 0] - H0q[0], bfl[jj, 1] - H0q[1], bfl[jj, 2] - H0q[2]   # riding rigidly instead
            rx = (H0r[0] + T[0, 0] * ox + T[0, 1] * oy + T[0, 2] * oz - tgt_prev[j, 0]) / dt
            ry = (H0r[1] + T[1, 0] * ox + T[1, 1] * oy + T[1, 2] * oz - tgt_prev[j, 1]) / dt
            rz = (H0r[2] + T[2, 0] * ox + T[2, 1] * oy + T[2, 2] * oz - tgt_prev[j, 2]) / dt
            ex, ey, ez = vtx - rx, vty - ry, vtz - rz
            st = min(1.0, TARGET_SPEED / max(np.sqrt(ex * ex + ey * ey + ez * ez), 1e-12))
            vtx, vty, vtz = rx + ex * st, ry + ey * st, rz + ez * st
            vnx, vny, vnz = (vtx + (vnx - vtx) * sdec[j], vty + (vny - vty) * sdec[j], vtz + (vnz - vtz) * sdec[j])
            rel = np.sqrt((vnx - vtx) ** 2 + (vny - vty) ** 2 + (vnz - vtz) ** 2)
            cap = MAX_SPEED
            if use_wind:
                cap = MAX_SPEED + np.sqrt((ubl[jj, 0] - wcar[r, 0]) ** 2 + (ubl[jj, 1] - wcar[r, 1]) ** 2 +
                                          (ubl[jj, 2] - wcar[r, 2]) ** 2)
            sp = min(1.0, cap / max(rel, 1e-12))
            vnx, vny, vnz = vtx + (vnx - vtx) * sp, vty + (vny - vty) * sp, vtz + (vnz - vtz) * sp
            for i in range(3):
                tgt_prev[j, i] = tg[jj, i]
            if contl[jj]:
                cx, cy, cz = 0.0, 0.0, 0.0
                if use_wind:
                    cx, cy, cz = wcar[r, 0], wcar[r, 1], wcar[r, 2]
                vnx, vny, vnz = (cx + (vnx - cx) * stick[j], cy + (vny - cy) * stick[j], cz + (vnz - cz) * stick[j])
            v[j, 0], v[j, 1], v[j, 2] = vnx, vny, vnz
            x[j, 0], x[j, 1], x[j, 2] = pl[jj, 0], pl[jj, 1], pl[jj, 2]

    @_jit
    def _nb_advance(cids, cptr, nsteps, rstride, rec_every, rec_f0, rec_start,
                    Lc, d0, alpha, dec, wgain, stick, sdec, rr, enable,
                    x, v, tgt_prev, Dst, tgt,
                    H0, Da, sc, sb, sm, bsc, bsr, wmean, wdisp, wt, wcar,
                    skind, sk, floor_z, has_floor,
                    kv, ae, ph, om, use_wind, use_turb,
                    dt, gz, samp, sweeps, ftl, xs, Ds, dep, who, kun,
                    la, lb, ld0, lk, lrr, len_, lmid, sa, sb2, sd0, sk2, ha, hc, hd0, hk, chain_of, is_root,
                    bend, bcos, carries, carry, H0p, Dap):
        """Advance the chains cids (one coupled group, or independent chains) by nsteps substeps in lockstep (substep i
        uses block row i * rstride), with velocity decay `dec`; every rec_every steps store a frame (first rec_f0), and
        rec_start >= 0 stores the current state first as that frame. State arrays x v tgt_prev Dst tgt are per bone in
        chain-major order and updated in place. la lb ld0 lk lrr len_ lmid: the lateral links of these chains; sa sb2
        sd0 sk2 their shear ties between particles and ha hc hd0 hk to a root head (chain hc). bend / bcos: the bend_max
        cone per bone; carries / carry (per chain): the share of the anchor's move each substep carries a chain along,
        from H0p / Dap (its root and frame on the substep before the first, updated in place)."""
        K = skind.shape[0]                                      # kun: the count the union's reach follows (>= K)
        N = x.shape[0]
        nl = la.shape[0]
        cand = np.empty(K + 1, np.int64)
        Sb, Nb = np.empty(K + 1), np.empty((K + 1, 3))
        p, pushed, push, ub, corr = np.empty((N, 3)), np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3)), \
            np.zeros((N, 3))
        hit, cont = np.zeros(N, np.bool_), np.zeros(N, np.bool_)
        lpush, lhit = np.zeros((nl, 3)), np.zeros(nl, np.bool_)
        before = np.empty((N, 3))                               # the targets before this substep's carry
        tpush = SMOOTH * np.log(kun + 1.0) + 1e-6               # nearer than this (m) to a shape, a push is possible
        cut = tpush + REACH
        if rec_start >= 0:
            for ci in range(cids.shape[0]):
                c = cids[ci]
                j0, j1 = cptr[c], cptr[c + 1]
                _nb_record(rec_start, j0, j1 - j0, H0[0, c], x, Dst, rr, enable, sc[0], sb[0], sm[0], bsc[0], bsr[0],
                           skind, sk, floor_z, has_floor, samp, cand, Sb, Nb, xs, Ds, dep, who)
            _nb_record_links(rec_start, 0, H0, chain_of, is_root, x, la, lb, lrr, len_, sc[0], sb[0], sm[0], bsc[0],
                             bsr[0], skind, sk, floor_z, has_floor, samp, cand, Sb, Nb, dep, who)
        for step in range(nsteps):
            r = step * rstride
            for ci in range(cids.shape[0]):
                c = cids[ci]
                j0, j1 = cptr[c], cptr[c + 1]
                for jj in range(j0, j1):
                    for i in range(3):
                        before[jj, i] = tgt_prev[jj, i]
                if carries and carry[c] > 0.0:
                    if step == 0:
                        _nb_carry(j0, j1, carry[c], H0p[c], Dap[c], H0[r, c], Da[r, c], x, v, tgt_prev)
                    else:
                        _nb_carry(j0, j1, carry[c], H0[r - rstride, c], Da[r - rstride, c], H0[r, c], Da[r, c], x, v,
                                  tgt_prev)
                _nb_pre(j1 - j0, j0, r, x, v, dec, wgain, wmean, wdisp, wt, kv, ae, ph, om, use_wind, use_turb, dt, gz[r],
                        p[j0:j1], ub[j0:j1], H0[r, c], Da[r, c], Dst[j0:j1], tgt[j0:j1], Lc[j0:j1], d0[j0:j1],
                        alpha[j0:j1], pushed[j0:j1], cont[j0:j1])
            for it in range(ITERS):                             # lengths, lateral and shear ties, collisions
                for ci in range(cids.shape[0]):
                    c = cids[ci]
                    j0, j1 = cptr[c], cptr[c + 1]
                    for sw in range(sweeps):
                        _nb_relax(j1 - j0, H0[r, c], p[j0:j1], Lc[j0:j1])
                if nl > 0:
                    _nb_lateral(la, lb, ld0, lk, p)
                if sa.shape[0] > 0:
                    _nb_lateral(sa, sb2, sd0, sk2, p)
                if ha.shape[0] > 0:
                    _nb_shear_heads(ha, hc, hd0, hk, p, H0, r)
                for ci in range(cids.shape[0]):
                    c = cids[ci]
                    j0, j1 = cptr[c], cptr[c + 1]
                    _nb_chain_push(j1 - j0, j0, H0[r, c], p[j0:j1], push[j0:j1], hit[j0:j1], rr, enable, bsc[r], bsr[r],
                                   sc[r], sb[r], sm[r], skind, sk, floor_z, has_floor, samp, cand, Sb, Nb, cut, tpush)
                    _nb_apply(j1 - j0, p[j0:j1], push[j0:j1], hit[j0:j1], pushed[j0:j1], cont[j0:j1])
                if nl > 0:
                    _nb_mid(r, H0, chain_of, is_root, la, lb, lrr, len_, lmid, p, pushed, cont, bsc[r], bsr[r], sc[r],
                            sb[r], sm[r], skind, sk, floor_z, has_floor, samp, cand, Sb, Nb, cut, tpush, lpush, lhit)
            for ci in range(cids.shape[0]):
                c = cids[ci]
                j0, j1 = cptr[c], cptr[c + 1]
                if step == 0:                                   # the anchor on the substep before this one
                    hq, dq = H0p[c], Dap[c]
                else:
                    hq, dq = H0[r - rstride, c], Da[r - rstride, c]
                _nb_post(j1 - j0, j0, r, x, v, p[j0:j1], ub[j0:j1], pushed[j0:j1], cont[j0:j1], corr[j0:j1], H0[r, c],
                         Da[r, c], Dst[j0:j1], tgt[j0:j1], Lc[j0:j1], d0[j0:j1], alpha[j0:j1], tgt_prev, sdec, stick, dt,
                         ftl, use_wind, wcar, bend, bcos[j0:j1], hq, dq, before[j0:j1])
            if rec_every > 0 and (step + 1) % rec_every == 0:
                f = rec_f0 + (step + 1) // rec_every - 1
                for ci in range(cids.shape[0]):
                    c = cids[ci]
                    j0, j1 = cptr[c], cptr[c + 1]
                    _nb_record(f, j0, j1 - j0, H0[r, c], x, Dst, rr, enable, sc[r], sb[r], sm[r], bsc[r], bsr[r], skind,
                               sk, floor_z, has_floor, samp, cand, Sb, Nb, xs, Ds, dep, who)
                _nb_record_links(f, r, H0, chain_of, is_root, x, la, lb, lrr, len_, sc[r], sb[r], sm[r], bsc[r], bsr[r],
                                 skind, sk, floor_z, has_floor, samp, cand, Sb, Nb, dep, who)
        if nsteps > 0:                                          # the next call starts from where the anchors are now
            rl = (nsteps - 1) * rstride
            for ci in range(cids.shape[0]):
                c = cids[ci]
                for i in range(3):
                    H0p[c, i] = H0[rl, c, i]
                    for k in range(3):
                        Dap[c, i, k] = Da[rl, c, i, k]


class _NumbaEngine:
    """The same dynamics as _NumpyEngine, chain by chain in compiled loops, chains spread over threads."""
    name = "numba"
    STATE = ("x", "v", "tgt", "tgt_prev", "Dst", "H0p", "Dap")

    def __init__(self, M, out, threads):
        self.M, self.out = M, out
        chains = M.chain_lists
        o = self.order = np.concatenate(chains).astype(np.int64)
        self.cptr = np.concatenate([[0], np.cumsum([len(b) for b in chains])]).astype(np.int64)

        def take(a):
            return np.ascontiguousarray(np.asarray(a)[o])

        self.Lc, self.d0, self.alpha, self.rr = take(M.L), take(M.d0), take(M.alpha), take(M.rad)
        self.wgain, self.stick, self.sdec = take(M.wgain), take(M.stick), take(M.sdecay)
        self.decay, self.heavy, self.enable = take(M.decay), take(M.heavy), take(M.enable_u)
        D, x = M.initial_state()
        self.x, self.Dst, self.v = take(x), take(D), np.zeros((M.N, 3))
        self.tgt, self.tgt_prev = self.x.copy(), self.x.copy()
        self.bcos, self.carry = take(M.bend_cos), np.ascontiguousarray(M.carry_root)     # per bone / per chain
        b0 = M.block([0], [0.0], [0.0])                         # the anchors on the substep before the first
        self.H0p, self.Dap = np.ascontiguousarray(b0.H0[0]), np.ascontiguousarray(b0.Da[0])
        P = M.P
        self.skind = np.concatenate([np.full(P[k]["n"], i) for i, k in enumerate(geom.KINDS)]).astype(np.int64)
        self.sk = np.zeros((M.K, 5))
        a = 0
        for kind in geom.KINDS:
            n, d = P[kind]["n"], P[kind]
            if kind in ("sphere", "capsule"):
                self.sk[a:a + n, 0] = d["R"]
            elif kind == "box":
                self.sk[a:a + n, 1:4], self.sk[a:a + n, 4] = d["half"], d["rnd"]
            else:
                self.sk[a:a + n, 0], self.sk[a:a + n, 1], self.sk[a:a + n, 4] = d["R"], d["hh"], d["rnd"]
            a += n
        F, N = M.F, M.N
        self.xs, self.Ds = np.zeros((F, N, 3)), np.zeros((F, N, 3, 3))
        self.dep, self.who = np.full((F, N), -1e300), np.full((F, N), -1, np.int64)
        # chains tied by lateral links form groups that advance together; a group is one unit of work for a thread
        inv = np.empty(M.N, np.int64)
        inv[o] = np.arange(M.N)
        self.chain_of = np.repeat(np.arange(len(chains)), [len(b) for b in chains]).astype(np.int64)
        self.is_root = np.zeros(M.N, np.bool_)
        self.is_root[self.cptr[:-1]] = True
        la, lb = inv[M.link_a], inv[M.link_b]
        top = list(range(len(chains)))

        def find(c):
            while top[c] != c:
                top[c] = top[top[c]]
                c = top[c]
            return c

        for a, b in zip(self.chain_of[la], self.chain_of[lb]):
            top[find(a)] = find(b)
        members, joined = {}, {}
        for c in range(len(chains)):
            members.setdefault(find(c), []).append(c)
        for k in range(len(la)):
            joined.setdefault(find(self.chain_of[la[k]]), []).append(k)
        units = sorted(members.items(), key=lambda kv: -sum(len(chains[c]) for c in kv[1]))     # biggest first
        want = threads if threads else (os.cpu_count() or 1)
        bins = [[] for _ in range(max(1, min(int(want), len(units))))]
        load = [0] * len(bins)
        for top_c, cs in units:                                 # each unit onto the lightest thread
            t = load.index(min(load))
            bins[t].append(top_c)
            load[t] += sum(len(chains[c]) for c in cs)
        sa, sb, ha = inv[M.shear_a], inv[M.shear_b], inv[M.shear_ha]       # shear ties: within the groups of their links
        self.groups = []
        for b in bins:
            if b:
                cids = np.array(sorted(c for top_c in b for c in members[top_c]), np.int64)
                idx = np.array(sorted(k for top_c in b for k in joined.get(top_c, [])), np.int64)
                si = np.array([k for k in range(len(sa)) if find(self.chain_of[sa[k]]) in b], np.int64)
                hi = np.array([k for k in range(len(ha)) if find(self.chain_of[ha[k]]) in b], np.int64)
                self.groups.append((cids, la[idx], lb[idx], np.ascontiguousarray(M.link_d0[idx]),
                                    np.ascontiguousarray(M.link_k[idx]), np.ascontiguousarray(M.link_rr[idx]),
                                    np.ascontiguousarray(M.link_enable_u[idx]),
                                    np.ascontiguousarray(M.link_mid[idx]).astype(np.bool_),
                                    sa[si], sb[si], np.ascontiguousarray(M.shear_d0[si]),
                                    np.ascontiguousarray(M.shear_k[si]), ha[hi], M.shear_hc[hi].astype(np.int64),
                                    np.ascontiguousarray(M.shear_hd0[hi]), np.ascontiguousarray(M.shear_hk[hi])))
        self.pool = ThreadPoolExecutor(len(self.groups)) if len(self.groups) > 1 else None

    def _shapes(self, blk):
        """Per-row shape arrays for the kernels: centres / capsule ends, box and cylinder axes, bounding spheres."""
        if hasattr(blk, "nb"):
            return blk.nb
        P, R, K = self.M.P, blk.R, self.M.K
        sc, sb, bsc, bsr = np.zeros((R, K, 3)), np.zeros((R, K, 3)), np.zeros((R, K, 3)), np.zeros((R, K))
        sm = np.tile(np.eye(3), (R, K, 1, 1))
        a = 0
        for kind in geom.KINDS:
            n = P[kind]["n"]
            if not n:
                continue
            w, s = blk.W[kind], slice(a, a + n)
            if kind == "sphere":
                sc[:, s], bsc[:, s], bsr[:, s] = w[0], w[0], w[1]
            elif kind == "capsule":
                sc[:, s], sb[:, s] = w[0], w[1]
                bsc[:, s], bsr[:, s] = 0.5 * (w[0] + w[1]), w[2] + 0.5 * np.linalg.norm(w[1] - w[0], axis=2)
            elif kind == "box":
                sc[:, s], sm[:, s], bsc[:, s], bsr[:, s] = w[0], w[1], w[0], np.linalg.norm(w[2], axis=2)
            else:
                sc[:, s], sm[:, s], bsc[:, s] = w[0], w[1], w[0]
                bsr[:, s] = np.sqrt(w[2][0] ** 2 + w[2][1] ** 2)
            a += n
        blk.nb = (sc, sb, sm, bsc, bsr)
        return blk.nb

    def _call(self, blk, nsteps, rstride, rec_every, rec_f0, rec_start, dec):
        M = self.M
        sc, sb, sm, bsc, bsr = self._shapes(blk)
        if blk.wind is None:
            z3, e3, e1 = np.zeros((blk.R, 3)), np.zeros((0, 3)), np.zeros(0)
            wind = (z3, z3, np.zeros(blk.R), z3, e3, e3, e1, e1, 0, 0)
        else:
            kv, ae, ph, om = blk.wind.modes
            wind = (blk.wmean, blk.wdisp, blk.wt, blk.wcar, kv, ae, ph, om, 1, int(bool(blk.wind.turbulence)))
        floor = (0.0, 0) if M.floor_z is None else (float(M.floor_z), 1)

        def go(grp):
            _nb_advance(grp[0], self.cptr, nsteps, rstride, rec_every, rec_f0, rec_start, self.Lc, self.d0, self.alpha,
                        dec, self.wgain, self.stick, self.sdec, self.rr, self.enable, self.x, self.v, self.tgt_prev,
                        self.Dst, self.tgt, blk.H0, blk.Da, sc, sb, sm, bsc, bsr,
                        *[np.ascontiguousarray(a) for a in wind[:4]], self.skind, self.sk, floor[0], floor[1],
                        *wind[4:8], wind[8], wind[9], M.dt, ((-9.81 * M.dt) * M.dt) * blk.g, M.samples, M.sweeps, M.ftl,
                        self.xs, self.Ds, self.dep, self.who, float(M.kun),
                        *grp[1:], self.chain_of, self.is_root, M.bends, self.bcos, M.carries, self.carry,
                        self.H0p, self.Dap)

        if self.pool is None:
            go(self.groups[0])
        else:
            for f in [self.pool.submit(go, g) for g in self.groups]:
                f.result()

    def settle(self, blk, steps):
        self._call(blk, steps, 0, 0, 0, -1, self.heavy)

    def start(self, v0):
        self.v += v0

    def record(self, f, blk, r):
        self._call(blk, 0, 0, 0, 0, f, self.decay)

    def run(self, blk, f_first):
        self._call(blk, blk.R, 1, self.M.substeps, f_first, -1, self.decay)

    def finish(self):
        o, out = self.order, self.out
        out.xs[:, o], out.Ds[:, o], out.dep[:, o], out.who[:, o] = self.xs, self.Ds, self.dep, self.who

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ---------------------------------------------------------------- simulate
def _nonfinite(M, eng, a, b):
    """Raise FloatingPointError for the first recorded frame in a..b-1 with a non-finite particle or bone frame."""
    xs, Ds = eng.xs, eng.Ds
    ok = np.isfinite(xs[a:b]).all(axis=(1, 2)) & np.isfinite(Ds[a:b]).all(axis=(1, 2, 3))
    if not ok.all():
        k = a + int(np.argmin(ok))
        bad = np.where(~(np.isfinite(xs[k]).all(1) & np.isfinite(Ds[k]).all((1, 2))))[0]
        names = [M.bones[eng.order[i]] for i in bad[:6]]
        raise FloatingPointError(f"strands: non-finite state at frame {M.f0 + k}: {names}")


def _copy_state(st):
    return {k: tuple(a.copy() for a in v) if isinstance(v, tuple) else v.copy() for k, v in st.items()}


LOOP_FADE_S = 0.5             # a loop's second run hands the clip back to the first over this long


def _hand_back(eng, first, k, M):
    """A loop's second run (from frame k, seeded with the first run's end) ends where it ends, not where the first did
    (hair lying on a surface keeps where it landed): from the frames on which the two runs lie nearest, the first run's
    take over again, crossfaded over LOOP_FADE_S, so the clip ends as the first run did and frame 0 goes on from that
    end. Rewrites eng's recorded frames; returns {"switch": [frame, frame], "switch_mm"}."""
    xs1, Ds1, dep1, who1 = first
    F, W = len(xs1), max(2, int(round(LOOP_FADE_S * M.fps)))
    a = k + 2                                           # after frame 0
    if F - a <= W:
        return {"switch": None, "switch_mm": None}
    d = np.linalg.norm(eng.xs[a:] - xs1[a:], axis=2).max(axis=1)
    win = np.lib.stride_tricks.sliding_window_view(d, W).max(axis=1)
    s = a + int(np.argmin(win))
    w = _smoothstep(np.arange(W) / (W - 1.0))[:, None]  # 0 -> 1: the first run takes over
    q2 = geom.mat_to_quat(eng.Ds[s:s + W].reshape(-1, 3, 3)).reshape(W, -1, 4)
    q1 = geom.mat_to_quat(Ds1[s:s + W].reshape(-1, 3, 3)).reshape(W, -1, 4)
    q1 = q1 * np.where(np.einsum("fnj,fnj->fn", q1, q2) < 0, -1.0, 1.0)[..., None]
    q = q2 * (1.0 - w[..., None]) + q1 * w[..., None]
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    eng.xs[s:s + W] = eng.xs[s:s + W] * (1.0 - w[..., None]) + xs1[s:s + W] * w[..., None]
    eng.Ds[s:s + W] = geom.quat_to_mat(q.reshape(-1, 4)).reshape(W, -1, 3, 3)
    h = s + W // 2
    eng.dep[h:], eng.who[h:] = dep1[h:], who1[h:]
    eng.xs[s + W:], eng.Ds[s + W:] = xs1[s + W:], Ds1[s + W:]
    return {"switch": [M.f0 + s, M.f0 + s + W - 1], "switch_mm": round(float(win.min()) * 1000, 2)}


def _smoothstep(x):
    """Smoothstep on [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def simulate(chains, shapes, src_pos, src_quat, rest_R, rest_p, anchor_src, params, frames, rig, fps=30.0, substeps=10,
             settle_s=1.5, wind=None, log=None, *, use_masks=False, anchor_free=geom.ANCHOR_FREE, engine="auto",
             threads=None, gravity=None, loop=None, shapes_total=None):
    """Simulate the chains over frames (f0, f1) inclusive.

    chains: geom.Chains whose head / end are already in world space (the armature's world matrix at the first frame
    applied to the armature-space rest); shapes: geom.Shapes; src_pos (F,S,3) / src_quat (F,S,4, w x y z, unit,
    sign-continuous): posed world frames of shapes.sources over the frames; rest_R (S,3,3) / rest_p (S,3): the rest
    frames of the bone sources in the same world placement (identity / zero for objects and the world); anchor_src (N,):
    source index of every chain bone's anchor bone (a bone source of `shapes`); params {family: {...}} overrides
    FAMILY_DEFAULTS; rig: the rig.json dict (its bodies decide which pairs collide). wind: a Wind or None (still air).
    fps and substeps set the time step 1 / (fps * substeps); the first frame is settled for settle_s seconds.
    use_masks / anchor_free: geom.enable_matrix's options (use the same in the `penetration` check). engine: "auto"
    (numba when installed), "numpy" or "numba"; threads: numba threads (default: the CPU count, at most one per chain).
    loop: an index into the frames (a clip that loops: its frame before clip time 0, the body posed there as on the
    last frame) or None: after the run, that frame takes the state the last frame left (positions, velocities,
    targets) and the frames after it are simulated again from it, so they go on from the clip's end. Result.loop is
    then {"frame", "residual_mm"}: how far the second run's last frame lies from the first's (what is left of a jump).
    shapes_total: the count of shapes the soft union's reach follows (the module doc's spec), at least those given;
    default those given. Returns a Result."""
    if loop is not None and not 0 <= int(loop) < frames[1] - frames[0]:
        raise ValueError(f"strands: loop = {loop}: the frame before clip time 0, inside the frames and before the last")
    t0 = time.perf_counter()
    if engine not in ("auto", "numpy", "numba"):
        raise ValueError(f"strands: engine must be auto, numpy or numba, not {engine!r}")
    if engine == "numba" and not HAVE_NUMBA:
        raise RuntimeError("strands: numba is not installed (pip install 'mk-mmd[fast]')")
    M = _Model(chains, shapes, src_pos, src_quat, rest_R, rest_p, anchor_src, params, frames, rig, fps, substeps, wind,
               use_masks, anchor_free, gravity)
    M.kun = M.K if shapes_total is None else int(shapes_total)
    if M.kun < M.K:
        raise ValueError(f"strands: shapes_total = {shapes_total}, fewer than the {M.K} shapes given")
    F, N = M.F, M.N
    out = _Out()
    out.xs, out.Ds = np.zeros((F, N, 3)), np.zeros((F, N, 3, 3))
    out.dep, out.who = np.full((F, N), -np.inf), np.full((F, N), -1, np.int64)
    use_numba = HAVE_NUMBA if engine == "auto" else engine == "numba"
    eng = _NumbaEngine(M, out, threads) if use_numba else _NumpyEngine(M, out)
    t1 = time.perf_counter()
    try:
        blk0 = M.block([0], [0.0], [0.0], settle=True)
        eng.settle(blk0, int(settle_s / M.dt))         # settle under gravity (and the air) on the first frame's pose
        eng.start(wind.carrier_at([0.0])[0] if wind is not None else 0.0)
        eng.record(0, blk0, 0)
        _nonfinite(M, eng, 0, 1)
        t2 = time.perf_counter()
        per_row = 8.0 * (M.K * 20 + len(M.roots) * 12 + 16) * 3               # block memory: about BLOCK_BYTES at most
        nfb = max(1, int(BLOCK_BYTES // (M.substeps * per_row)))
        for kb in range(0, F - 1, nfb):
            ke = min(kb + nfb, F - 1)
            ks = np.repeat(np.arange(kb, ke), M.substeps)
            taus = np.tile(np.arange(1, M.substeps + 1) / M.substeps, ke - kb)
            eng.run(M.block(ks, taus, (ks + taus) / M.fps), kb + 1)
            _nonfinite(M, eng, kb + 1, ke + 1)
            if log:
                log(f"strands: simulated frame {M.f0 + ke}")
        res_loop = None
        if loop is not None:                            # the clip loops: its start goes on from its end
            k = int(loop)
            first = [eng.xs.copy(), eng.Ds.copy(), eng.dep.copy(), eng.who.copy()]
            end = _copy_state({a: getattr(eng, a) for a in eng.STATE})
            for a, v in _copy_state(end).items():
                setattr(eng, a, v)
            eng.record(k, M.block([k], [0.0], [k / M.fps]), 0)
            for kb in range(k, F - 1, nfb):
                ke = min(kb + nfb, F - 1)
                ks = np.repeat(np.arange(kb, ke), M.substeps)
                taus = np.tile(np.arange(1, M.substeps + 1) / M.substeps, ke - kb)
                eng.run(M.block(ks, taus, (ks + taus) / M.fps), kb + 1)
                _nonfinite(M, eng, kb + 1, ke + 1)
            res_loop = {"frame": M.f0 + k,
                        "residual_mm": round(float(np.linalg.norm(eng.x - end["x"], axis=1).max()) * 1000, 2)}
            res_loop.update(_hand_back(eng, first, k, M))
        eng.finish()
    finally:
        eng.close()
    t3 = time.perf_counter()
    res = Result()
    res.frames, res.x, res.D = (M.f0, M.f0 + F - 1), out.xs, out.Ds
    b = np.maximum(out.dep, 0.0)
    res.pen = np.stack([b.max(1), np.median(b, 1), (b > 0.002).sum(1)], 1).astype(float)
    jb = np.argmax(out.dep, axis=1)
    d = out.dep[np.arange(F), jb]
    res.worst = [(float(max(d[k], 0.0)), M.bones[jb[k]], M.labels[out.who[k, jb[k]]] if d[k] > 0 else "-")
                 for k in range(F)]
    res.labels = M.labels
    res.anchor_pos, res.anchor_rot, res.anchor_rest_rot = M.anchor_pos, M.anchor_rot, M.rest_R[M.a_src]
    res.links, res.link_rest = np.stack([M.link_a, M.link_b], 1), M.link_d0
    res.engine = eng.name
    res.timings = {"setup": round(t1 - t0, 3), "settle": round(t2 - t1, 3), "run": round(t3 - t2, 3)}
    res.loop = res_loop
    return res


# ---------------------------------------------------------------- bake + report
def _continuous(q):
    """Quaternions (F, ..., 4) with signs flipped so that neighbours along axis 0 have a non-negative dot product."""
    dots = np.einsum("f...j,f...j->f...", q[1:], q[:-1])
    flip = np.cumprod(np.concatenate([np.ones((1,) + dots.shape[1:]), np.where(dots + 1e-12 < 0, -1.0, 1.0)]), axis=0)
    return q * flip[..., None]


def quats_from_matrices(Rs):
    """(F,S,3,3) rotations -> (F,S,4) unit quaternions w x y z, sign-continuous over the frames: what `simulate`'s
    src_quat wants (matrices with scale removed first, e.g. geom.unscaled)."""
    Rs = np.asarray(Rs, float)
    return _continuous(geom.mat_to_quat(Rs.reshape(-1, 3, 3)).reshape(Rs.shape[:2] + (4,)))


def local_quats(chains, res, rest_R_bones):
    """(F,N,4) bone-local rotation quaternions (w x y z, sign-continuous in time) that put every chain bone where the
    simulation says: q = D_parent^T D (the bone's turn in world axes beyond its parent's), local = B^T q B with B the
    bone's rest rotation (rest_R_bones (N,3,3), in the same world placement as the simulation's rest frames). A chain
    root's parent is its anchor: D_anchor = anchor_rot @ anchor_rest_rot^T. Key these on every simulated frame with
    linear interpolation."""
    F, N = res.x.shape[:2]
    par = np.asarray(chains.parent, int)
    Da = res.anchor_rot @ np.transpose(res.anchor_rest_rot, (0, 2, 1))[None]
    Dp = np.where((par < 0)[None, :, None, None], Da, res.D[:, np.maximum(par, 0)])
    q = np.swapaxes(Dp, -1, -2) @ res.D
    B = np.asarray(rest_R_bones, float)[None]
    ql = geom.mat_to_quat((np.swapaxes(B, -1, -2) @ q @ B).reshape(-1, 3, 3)).reshape(F, N, 4)
    if not np.isfinite(ql).all():
        bad = np.where(~np.isfinite(ql).all((0, 2)))[0]
        k = np.where(~np.isfinite(ql[:, bad[0]]).all(1))[0]
        raise FloatingPointError(f"strands: non-finite rotation for {chains.bones[bad[0]]} at frames "
                                 f"{(res.frames[0] + k)[:6].tolist()}")
    return _continuous(ql)


def report(chains, res, window):
    """Per family over frames window=(a, b) inclusive, in the chain anchor's frame: median frame-to-frame change in
    velocity ('jerk') vs median speed (mm) and their ratio (Bullet hair while a character sits: ~1.4; calm solved hair
    ~0.4; dancing ~0.36), plus the residual penetration of segment points into any shape."""
    f0 = res.frames[0]
    a, b = window[0] - f0, window[1] - f0 + 1
    if a < 0 or b > len(res.x) or b - a < 3:
        raise ValueError(f"strands: report window {tuple(window)} needs >= 3 frames inside {res.frames}")
    x = np.einsum("fnji,fnj->fni", res.anchor_rot[a:b], res.x[a:b] - res.anchor_pos[a:b]) * 1000.0
    acc = np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=2)
    vel = np.linalg.norm(x[1:] - x[:-1], axis=2)
    out = {}
    fam = np.array(chains.family)
    for f in sorted(set(chains.family)):
        sel = np.where(fam == f)[0]
        ma, mv = float(np.median(acc[:, sel])), float(np.median(vel[:, sel]))
        out[f] = dict(jerk_mm=round(ma, 3), speed_mm=round(mv, 3), ratio=round(ma / max(mv, 1e-6), 2),
                      jerk_p95_mm=round(float(np.percentile(acc[:, sel], 95)), 2))
    k = a + int(np.argmax(res.pen[a:b, 0]))
    deep = {}
    for d, bone, tag in res.worst[a:b]:
        if d > 0.002:
            deep[tag] = deep.get(tag, 0) + 1
    out["penetration_mm"] = dict(max=round(float(res.pen[k, 0]) * 1000, 2), at_frame=f0 + k, bone=res.worst[k][1],
                                 into=res.worst[k][2], median=round(float(np.median(res.pen[a:b, 1])) * 1000, 3),
                                 frames_over_2mm_by_shape=dict(sorted(deep.items(), key=lambda kv: -kv[1])[:5]))
    return out


# ---------------------------------------------------------------- command line
def main(argv=None):
    """python -m mkmmd.solvers.strands IN.npz OUT.npz (module docstring: the file formats). Returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print("usage: python -m mkmmd.solvers.strands IN.npz OUT.npz", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    try:
        with np.load(argv[0], allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        spec = json.loads(str(a["spec"]))
        rig = spec["rig"]
        fps = float(spec.get("fps", 30.0))
        chains = geom.Chains(rig, spec.get("families"))
        chains.head, chains.end = np.asarray(a["head"], float), np.asarray(a["end"], float)
        if chains.head.shape != (len(chains), 3) or chains.end.shape != (len(chains), 3):
            raise ValueError(f"head / end must be ({len(chains)}, 3) for the chains of families {spec.get('families')}")
        armature = spec.get("armature", "")
        shapes = geom.Shapes()
        for s in spec["sources"]:
            shapes.src(*s)
        n_src = len(shapes.sources)
        if spec.get("model_bodies", True):
            geom.model_shapes(shapes, rig, armature, skip_bones=chains.chain_bones)
        for it in spec.get("colliders", []):
            shapes.add_item(it)
        anchor_src = np.array([shapes.src("bone", armature, name) for name in chains.anchor])
        if len(shapes.sources) != n_src:
            raise ValueError(f"spec.sources lacks {shapes.sources[n_src:]}")
        wind = Wind(spec.get("wind"), a.get("carrier_vel"), fps) if spec.get("wind") is not None or "carrier_vel" in a \
            else None
        frames = tuple(int(f) for f in spec["frames"])
        window = tuple(int(f) for f in spec.get("window", frames))
        bone_rest_R = np.asarray(a["bone_rest_R"], float)
    except (KeyError, ValueError, OSError, json.JSONDecodeError) as e:
        print(f"strands: bad input: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    log = lambda m: print(m, file=sys.stderr, flush=True)                       # noqa: E731
    try:
        res = simulate(chains, shapes, a["src_pos"], a["src_quat"], a["rest_R"], a["rest_p"], anchor_src,
                       spec.get("params"), frames, rig, fps, int(spec.get("substeps", 10)),
                       float(spec.get("settle_s", 1.5)), wind, log, use_masks=bool(spec.get("use_masks", False)),
                       anchor_free=float(spec.get("anchor_free", geom.ANCHOR_FREE)), engine=spec.get("engine", "auto"),
                       threads=spec.get("threads"), gravity=a.get("gravity"),
                       loop=None if spec.get("loop") is None else int(spec["loop"]) - frames[0],
                       shapes_total=spec.get("shapes_total"))
        quats = local_quats(chains, res, bone_rest_R)
        rep = report(chains, res, window)
    except (ValueError, RuntimeError) as e:                                    # bad input, or numba asked for but absent
        print(f"strands: bad input: {e}", file=sys.stderr)
        return 2
    except FloatingPointError as e:
        print(str(e), file=sys.stderr)
        return 3
    info = {"bones": chains.bones, "frames": list(res.frames), "engine": res.engine, "report": rep,
            "seconds": dict(res.timings, total=round(time.perf_counter() - t0, 3))}
    if res.loop is not None:
        info["loop"] = res.loop
    np.savez(argv[1], quats=quats, x=res.x, pen=res.pen, report=np.array(json.dumps(info, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
