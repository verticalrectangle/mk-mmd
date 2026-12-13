"""Bones, dynamic rigid bodies and joints for the outfit's chains (numpy only).

Same conventions as the hair part (PMX collision groups 0..15): the body's static colliders are group 0 and ignore
themselves; dynamic chain bodies of the outfit live in groups 7 (ribbons), 9 (skirt), 10 (sleeves), 11 (collar), the
first body of every chain in group 8 which also ignores group 0 (a root never fights the body it hangs from, exactly the
pairs mk's strand solver skips near a chain root). All dynamic groups ignore each other. The static colliders a
garment wears for its own cloth (Rig.shell: the surface of a loose knit, which the body's colliders lie well inside)
are group 12 and ignore every group but the sleeves': in MMD they stop a sleeve's bag and nothing else (a skirt's
chains start inside them); mk's strand solver, which skips what overlaps at rest, lets the hair lie on them too."""
import itertools

import numpy as np

from .. import geo as MG
from ..part import Bone, Joint, RigidBody
from . import outfit_geo as G

GROUPS = {"ribbon": 7, "skirt": 9, "sleeve": 10, "coat": 11}
ROOT_GROUP = 8
DYNAMIC = (4, 5, 6, 7, 8, 9, 10, 11)
WORN = 12

# per kind: mass, damping (lin, ang), friction, swing limits about the two bend axes (rad), twist (rad), spring; `tie`:
# the sideways joints between neighbouring chains (Rig.tie): their swing (rad), stretch (x their length) and springs
PHYSICS = {
    "skirt": dict(mass=0.25, damp=(0.93, 0.95), friction=0.45, swing=(0.85, 0.30), twist=0.10, spring=(10.0, 10.0, 6.0)),
    "ribbon": dict(mass=0.12, damp=(0.90, 0.93), friction=0.30, swing=(0.70, 0.70), twist=0.40, spring=(2.0, 2.0, 1.0)),
    "sleeve": dict(mass=0.10, damp=(0.92, 0.94), friction=0.35, swing=(0.70, 0.40), twist=0.15, spring=(8.0, 8.0, 4.0)),
    "coat": dict(mass=0.10, damp=(0.92, 0.94), friction=0.35, swing=(0.45, 0.30), twist=0.10, spring=(10.0, 10.0, 5.0)),
}
TIE = dict(swing=0.6, stretch=0.25, spring_move=(10.0, 10.0, 10.0), spring_rot=(4.0, 4.0, 4.0))
MIN_RADIUS = 0.004              # a capsule sized by the room it has (Rig.ring) is never thinner than this


def euler_xyz(R):
    """XYZ Euler angles (rad, Blender convention R = Rz Ry Rx) of a rotation matrix."""
    ry = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    if abs(R[2, 0]) < 0.999999:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return (float(rx), float(ry), float(rz))


def euler_matrix(e):
    """Rotation matrix of XYZ Euler angles (rad, Blender convention R = Rz Ry Rx): the inverse of `euler_xyz`."""
    rx, ry, rz = (float(x) for x in e)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def body_sdf(points, rb):
    """Signed distance (negative inside) of points (n, 3) to the shape of a RigidBody: a sphere (r), a capsule (r, straight
    height) along its local Z, or a box (half extents), placed at `location` with the XYZ Euler `rotation` (model space)."""
    P = np.atleast_2d(np.asarray(points, float))
    L = (P - np.asarray(rb.location, float)) @ euler_matrix(rb.rotation)          # into the body's frame
    if rb.shape == "sphere":
        return np.linalg.norm(L, axis=1) - rb.size[0]
    if rb.shape == "capsule":
        z = np.clip(L[:, 2], -0.5 * rb.size[1], 0.5 * rb.size[1])
        return np.linalg.norm(L - np.stack([np.zeros_like(z), np.zeros_like(z), z], 1), axis=1) - rb.size[0]
    q = np.abs(L) - np.asarray(rb.size, float)
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)


def union_sdf(points, bodies):
    """Smallest `body_sdf` over several bodies (+inf without any): the distance to the union of their shapes."""
    out = np.full(len(np.atleast_2d(points)), np.inf)
    for rb in bodies:
        out = np.minimum(out, body_sdf(points, rb))
    return out


def chain_clearance(pts, radius, bodies, samples=7):
    """Clearance (m) of every capsule of a chain through `pts` (k + 1 points, bone k = pts[k] -> pts[k + 1], capsule radius
    `radius`, scalar or per bone) from the union of `bodies`: the smallest axis-to-shape distance minus the radius, per bone
    (negative = overlap)."""
    pts = np.asarray(pts, float)
    rad = np.broadcast_to(np.asarray(radius, float), (len(pts) - 1,))
    t = np.linspace(0.0, 1.0, samples)[:, None]
    out = np.empty(len(pts) - 1)
    for k in range(len(pts) - 1):
        seg = pts[k] + t * (pts[k + 1] - pts[k])
        out[k] = union_sdf(seg, bodies).min() - rad[k]
    return out


def frame_z(axis, x_hint):
    """Rotation matrix with Z = axis and X as close to x_hint as possible (columns x, y, z)."""
    z = np.asarray(axis, float)
    z = z / max(np.linalg.norm(z), 1e-12)
    x = np.asarray(x_hint, float) - z * np.dot(x_hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


class Rig:
    """Accumulates bones, bodies and joints."""

    def __init__(self):
        self.bones, self.bodies, self.joints = [], [], []

    def chain(self, names, pts, anchor, kind, radius, anchor_body=None, x_hint=(1.0, 0.0, 0.0), name_en=None,
              physics=None, dynamic=True, layer=0, stout=False):
        """A line of connected bones names[k]: pts[k] -> pts[k + 1] (len(pts) == len(names) + 1), the first one a child of
        `anchor`; a capsule body for every bone and a spring joint to its predecessor (the first to `anchor_body`). A
        capsule is `radius` thick but fits in its bone (0.45 of its length at most), unless `stout`: a bag's, thicker
        than its bones are long."""
        pts = np.asarray(pts, float)
        n = len(names)
        ph = dict(PHYSICS[kind])
        ph.update(physics or {})
        grp = GROUPS[kind]
        rad = np.broadcast_to(np.asarray(radius, float), (n,))
        prev = anchor_body
        for k in range(n):
            a, b = pts[k], pts[k + 1]
            self.bones.append(Bone(name=names[k], head=tuple(float(x) for x in a), tail=tuple(float(x) for x in b),
                                   parent=names[k - 1] if k else anchor, tail_bone=names[k + 1] if k + 1 < n else "",
                                   name_en=(name_en[k] if name_en else ""), layer=layer))
            if not dynamic:
                continue
            length = float(np.linalg.norm(b - a))
            r = float(rad[k] if stout else min(rad[k], 0.45 * length))
            R = frame_z(b - a, x_hint)
            root = k == 0
            self.bodies.append(RigidBody(
                name=names[k], bone=names[k], shape="capsule", size=(r, max(length - 2 * r, 0.002), 0.0),
                location=tuple(float(x) for x in (a + b) / 2), rotation=euler_xyz(R), mode="dynamic",
                group=ROOT_GROUP if root else grp, no_collide=((0,) + DYNAMIC) if root else DYNAMIC,
                mass=ph["mass"] * (0.5 if root else 1.0), damping=ph["damp"], friction=ph["friction"]))
            if prev is not None:
                sx, sy = ph["swing"]
                tw = ph["twist"]
                kx, ky, kz = ph["spring"]
                self.joints.append(Joint(
                    name=f"J_{names[k]}", a=prev, b=names[k], location=tuple(float(x) for x in a), rotation=euler_xyz(R),
                    rot_lo=(-sx, -sy, -tw), rot_hi=(sx, sy, tw), spring_rot=(kx, ky, kz)))
            prev = names[k]
        return names

    def shell(self, name, bone, a, b, radius):
        """A static capsule from a to b (its hemispheres' centres) riding `bone`: a piece of the surface of a garment
        that stands off her body, for what hangs beside it to lie on (module docstring: group 12). Returns the body."""
        self.bodies.append(RigidBody(name=name, bone=bone, shape="capsule", **MG.capsule_between(a, b, radius),
                                     mode="static", group=WORN,
                                     no_collide=tuple(g for g in range(16) if g != GROUPS["sleeve"])))
        return self.bodies[-1]

    def tie(self, chains, closed=False, physics=None):
        """Sideways joints between the bodies of neighbouring chains (`chains`: lists of bone names in order along a row,
        or round a ring with `closed`), bone k of one to bone k of the next: MMD moves them as one sheet, and the rig
        description lists them as each chain's `ties` (mk's strand solver then holds the chains at their distance).
        Returns the joints' names."""
        tp = dict(TIE)
        tp.update(physics or {})
        heads = {b.name: np.asarray(b.head, float) for b in self.bones}
        tails = {b.name: np.asarray(b.tail, float) for b in self.bones}
        bodies = {rb.name for rb in self.bodies}
        pairs = list(itertools.pairwise(chains)) + ([(chains[-1], chains[0])] if closed and len(chains) > 2 else [])
        out = []
        for ca, cb in pairs:
            for a, b in zip(ca, cb):
                if a not in bodies or b not in bodies:
                    continue
                pa, pb = 0.5 * (heads[a] + tails[a]), 0.5 * (heads[b] + tails[b])
                d = float(np.linalg.norm(pb - pa))
                st, sw = tp["stretch"] * d, tp["swing"]
                out.append(f"J_{a}_{b}")
                self.joints.append(Joint(
                    name=out[-1], a=a, b=b, location=tuple(float(x) for x in (pa + pb) / 2),
                    rotation=euler_xyz(frame_z(pb - pa, tails[a] - heads[a])), move_lo=(-st, -st, -st),
                    move_hi=(st, st, st), rot_lo=(-sw, -sw, -sw), rot_hi=(sw, sw, sw),
                    spring_move=tuple(tp["spring_move"]), spring_rot=tuple(tp["spring_rot"])))
        return out

    def ring(self, names, pts, anchor, kind, radius, statics=(), anchor_body=None, english="Chain", physics=None,
             closed=True):
        """Chains round her like a skirt's: `names[r][c]` (row r, column c; column 0 at the middle of her front, counted
        toward her left) through `pts` (C, R + 1, 3), hung from the bone `anchor`, each tied sideways to its neighbours
        round the ring. A capsule is `radius` thick, or as thin as the room to the static colliders `statics` at rest
        leaves it (MIN_RADIUS at least); a capsule inside one at rest is thrown out by physics, so past a chain's
        first bone (which collides with nothing of the body) its points are moved level away from the ring's middle
        until a capsule of MIN_RADIUS has room. Without `anchor_body` they are bones alone. `physics` overrides keys of
        the kind's PHYSICS (a firmer skirt). `closed` false: the last column is not tied to the first (an open ring:
        a coat's fronts). Returns the radii (C, R)."""
        pts = np.array(pts, float)
        C, R = pts.shape[0], pts.shape[1] - 1
        room = np.full((C, R), np.inf)
        if len(statics):
            away = pts[..., :2] - pts[..., :2].mean((0, 1))
            away = np.concatenate([away / np.maximum(np.linalg.norm(away, axis=2, keepdims=True), 1e-9),
                                   np.zeros((C, R + 1, 1))], 2)
            for _ in range(8):
                room = np.array([chain_clearance(pts[c], 0.0, statics) for c in range(C)])
                short = np.maximum(MIN_RADIUS + 0.0015 - room, 0.0)
                short[:, 0] = 0.0
                if not short.any():
                    break
                push = np.zeros((C, R + 1))
                push[:, 1:] = short                         # a bone's two ends, but never a chain's head
                push[:, 1:-1] = np.maximum(push[:, 1:-1], short[:, 1:])
                pts += away * push[..., None]
        rad = np.clip(room - 0.001, MIN_RADIUS, radius)
        for c in range(C):
            self.chain([names[r][c] for r in range(R)], pts[c], anchor, kind, rad[c], anchor_body=anchor_body,
                       x_hint=G.tangent_ccw(c * G.TAU / C), name_en=[f"{english}{c:02d}_{r + 1}" for r in range(R)],
                       physics=physics, dynamic=anchor_body is not None)
        if anchor_body is not None:
            self.tie([[names[r][c] for r in range(R)] for c in range(C)], closed=closed)
        return rad


def hung_heights(z_free, z_end, rows, root):
    """Heights (rows,) of the heads of the rows of a ring of chains, from `z_free` (the first row's heads: where what
    hangs lets go of the body) down toward `z_end` (where the last bone ends): the first bone is `root` metres long, the
    others share the rest evenly. A chain's first capsule collides with nothing of the body (ROOT_GROUP), so a short
    root leaves what swings to the capsules that do."""
    if rows < 2:
        return np.array([float(z_free)])
    return np.concatenate([[float(z_free)], np.linspace(z_free - root, z_end, rows)[:-1]])


def ring_weights(theta, z, names, z_nodes, z_top, w_top, columns):
    """Skin weights for the vertices of a surface hung from chains arranged in columns around an axis: vertex i is at angle
    theta[i] and "height" z[i] (larger = nearer the root; any monotonic coordinate along the chains); names[r][c] are the
    chain bones (row r = 0.., column c); z_nodes[r] the height of row r's head and z_top the root height. Above the first
    node the body's own weights `w_top` blend (smoothstep) into row 1; between nodes linear; below the last node row R;
    between the two nearest columns smooth-linear (columns at theta_c = c * 2pi / columns)."""
    n = len(z)
    R = len(z_nodes)
    nodes = np.concatenate([[z_top], z_nodes])
    # continuous row index p: 0 at the seam, 1..R at the nodes (z decreasing)
    p = np.interp(-np.asarray(z), -nodes, np.arange(R + 1.0))
    i = np.minimum(np.floor(p).astype(int), R - 1)
    fr = p - i
    fr = np.where(p >= R, 1.0, fr)
    i = np.where(p >= R, R - 1, i)
    Rw = np.zeros((n, R + 1))                                  # column 0: the body, 1..R: rows
    t = np.where(i == 0, G.smoothstep(fr), fr)
    rows = np.arange(n)
    Rw[rows, i] += 1.0 - t
    Rw[rows, i + 1] += t
    u = (np.asarray(theta) % G.TAU) / (G.TAU / columns)
    c0 = np.floor(u).astype(int) % columns
    c1 = (c0 + 1) % columns
    f = u - np.floor(u)
    fw = 0.5 * (f + G.smoothstep(f))
    out = {}
    for b, a in w_top.items():
        out[b] = np.asarray(a, float) * Rw[:, 0]
    for r in range(R):
        wr = Rw[:, r + 1]
        if not wr.any():
            continue
        for c in range(columns):
            w = wr * ((1.0 - fw) * (c0 == c) + fw * (c1 == c))
            if w.any():
                out[names[r][c]] = out.get(names[r][c], 0.0) + w
    return out
