"""Keyed legs, bpy-free (docs/design.md: Perform, `legs`): a dancer's feet and pelvis moved by keys of her own, in her
own frame, on top of everything else that moves them (a spin's turned stance, a marionette's hang, a kick). A foot's
keys are `[t, x, y, z, point, heel]`: its ankle's offset in metres from where the pose stands it (x her left, y behind
her, z up), the foot pointed `point` degrees of the way onto its leg's line (90: the toes carry the line from her hip
joint through the ankle on, `aim`) and its heel raised `heel` degrees about the ball of the foot (a rise onto the half
toe, the toes flat on the floor). `hips` keys
`[t, x, y, z]` move the hips (the `center` bone) with the feet left where they are, so the knees take it; `pelvis` keys
`[t, roll, yaw, pitch]` turn the pelvis (the `lower_body` bone): its left side down, toward her left, tipped forward.
Every column is eased as `mkmmd.core.perform.eased_keys` eases a lean (stop to stop, passing the keys it only goes
through), held before the first key and after the last; columns left off a key row are 0."""
import numpy as np

from . import perform as PF

KEYS = ("L", "R", "hips", "pelvis")
RIDE = 0.05        # m: a keyed foot whose toes are this far off the floor (or more) goes with the hips
TOE = 0.10         # m: ankle to toes, so pointing a foot `point` drops its toes TOE * sin(point)
WIDTH = {"L": 5, "R": 5, "hips": 3, "pelvis": 3}


def _columns(ts, rows, width, where):
    """(n, width) eased columns of key rows [t, v1, v2, ...] (missing trailing values 0)."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(f"{where}: a list of keys [t, ...] is needed")
    for r in rows:
        if not isinstance(r, (list, tuple)) or not 2 <= len(r) <= width + 1:
            raise ValueError(f"{where}: a key is [t, ...] with 1 to {width} values, not {r!r}")
    ts = np.asarray(ts, float)
    rows = sorted(([float(x) for x in r] + [0.0] * (width + 1 - len(r)) for r in rows), key=lambda r: r[0])
    return np.stack([PF.eased_keys(ts, [[r[0], r[c]] for r in rows]) for c in range(1, width + 1)], 1)


def plan(ts, spec, where="legs"):
    """{"feet": {side: (n, 3) m}, "point": {side: (n,) rad}, "heel": {side: (n,) rad}, "hips": (n, 3) m,
    "pelvis": (n, 3) rad (roll, yaw, pitch)} of a `legs` table; what it leaves out is zeros. Raises ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"{where}: a table {{L, R, hips, pelvis}} of key lists")
    bad = sorted(set(spec) - set(KEYS))
    if bad:
        raise ValueError(f"{where}: unknown key {bad[0]!r} (known: {', '.join(KEYS)})")
    n = len(ts)
    out = {"feet": {}, "point": {}, "heel": {}, "hips": np.zeros((n, 3)), "pelvis": np.zeros((n, 3))}
    for s in ("L", "R"):
        c = _columns(ts, spec[s], WIDTH[s], f"{where}.{s}") if s in spec else np.zeros((n, 5))
        out["feet"][s], out["point"][s], out["heel"][s] = c[:, :3], np.radians(c[:, 3]), np.radians(c[:, 4])
    if "hips" in spec:
        out["hips"] = _columns(ts, spec["hips"], 3, f"{where}.hips")
    if "pelvis" in spec:
        out["pelvis"] = np.radians(_columns(ts, spec["pelvis"], 3, f"{where}.pelvis"))
    return out


def ride(z, point=0.0, lift=0.0):
    """The share (0..1) of the hips' move a keyed foot takes: 0 while its toes are on the floor (planted: a tendu, a
    brush, a foot flat; the knee takes a sinking hip), 1 once they are RIDE clear of it (a leg held out keeps its length
    and line as she sinks or shifts), smoothstep between. The toes' clearance is the foot's keyed height `z` plus the
    whole body's `lift` (a rise: in the air every foot rides) less what pointing it `point` (rad) drops its toes."""
    clear = np.asarray(z, float) + np.asarray(lift, float) - TOE * np.sin(np.asarray(point, float))
    u = np.clip(clear / RIDE, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def ride_move(z, point, lift, side, behind, dip):
    """(n, 3) the offsets a keyed foot takes from the hips' move (`side`, `behind`, `dip` down, each (n,)), in the share
    `ride` gives it; never so far down that its toes would go under the floor (a foot stepping while she sinks into a
    plié comes down onto the floor, not through it)."""
    z, point, lift = (np.asarray(v, float) for v in (z, point, lift))
    r = ride(z, point, lift)
    clear = np.maximum(z + lift - TOE * np.sin(point), 0.0)
    down = np.minimum(r * np.asarray(dip, float), clear)
    return np.stack([r * np.asarray(side, float), r * np.asarray(behind, float), -down], 1)


def aim(toe, leg, share):
    """(n, 4) rotations (w, x, y, z) that point a foot: each turns the foot's toe direction `toe` ((3,) or (n, 3), from
    the ankle to the toes) toward the line of its leg `leg` ((n, 3), from the hip joint to the ankle) by `share` ((n,),
    0..1) of the angle between them, so at 1 the foot carries the leg's line on, the ankle stretched (a pointed foot on a
    leg held out behind points back, on a leg kicked forward forward and up: never a hook at the end of the line)."""
    leg = np.asarray(leg, float)
    a = np.broadcast_to(np.asarray(toe, float), leg.shape)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = leg / np.maximum(np.linalg.norm(leg, axis=1, keepdims=True), 1e-9)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(s, np.einsum("ij,ij->i", a, b)) * np.clip(np.asarray(share, float), 0.0, 1.0)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s, 1e-9)[:, None], np.array([1.0, 0.0, 0.0]))
    return np.concatenate([np.cos(ang / 2.0)[:, None], axis * np.sin(ang / 2.0)[:, None]], 1)
