"""Everyday props (`card = "library:paper_cowboy_hat"`, `"library:backpack"`, `"library:school_desk"`,
`"library:spiral_notebook"`, `"library:pencil"`, `"library:paper_ball"`, `"library:closet_interior"`; docs/design.md:
Props), numpy only: the options, the meshes, the motions on clip seconds and the cards. The Blender side is
mkmmd/blender/library/props/everyday_props.py. Sized for a figure about 1.5 m tall to the top of her head.

Frames: +Z up, -Y the prop's front (where a person stands or looks from), lengths in metres.

  * the paper cowboy hat (a child's): a crown of card pinched in front with a crease along its top, a narrow brim
    rolled up hard at the sides (from the front a shallow bowl), a band round the crown's foot and holes cut
    in the crown's top for a wearer's ears, each ringed by a rolled card lip (`cuts`: upright elliptic cylinders cut out
    of every paper they meet, their edges rolled too; `crown`: the crown a paper of its own). Its origin is the middle of its SEAT (the
    inside of the band where it rests on a head), so `attach = "<cast>:head"` with `attach_rot = [-90, 0, 0]` stands it
    on a head bone; `use.anchor` `seat`, `crown`, `post` (the point inside the crown a post's top holds), `ear_<i>`,
    `brim_front`.
  * the backpack: a soft body, a front pocket, a grab loop and two shoulder straps laid over a wearer's shoulders
    (`fit = {width, spread, shoulder, over}`: the strap's width, its half spacing, the shoulder's top over the origin
    and the chest's front ahead of the back panel; `straps = "loose"` lays them flat down its back instead); its
    origin the middle of its back panel (the side against a back), which faces -Y; the bag stands out along +Y.
    `strap_path = [[x, y, z, nx, ny, nz], ...]` fits the straps to one wearer instead: the +X strap's centre line laid
    on her surface (the bag's frame, metres, not scaled by `size`) with the surface's outward normal at each point,
    mirrored for -X; each a flat band lying on that surface (`fit.width` wide, 4 mm thick), in its own object.
    `drop = [t, h]`: it falls from `h` m up, lands ON `t` standing, and tips over onto its back.
  * the school desk: an American one-piece desk: a moulded seat and back, a laminate top in front of it (-Y) on a
    bent-tube frame, the top's arm on the sitter's right (-X), a book tray under the top.
  * the spiral notebook: lying open, two ruled pages on a cover with a wire coil down the middle; origin the middle of
    the coil at the pages' bottom edge (the reader's side, -Y), the pages along +Y. `keyed = true` makes the right page a
    flat card in the `key` colour (a picture is keyed into it) instead of ruled paper.
  * the pencil: a hexagonal painted barrel, a sharpened cone and its lead, a ferrule and an eraser; origin its tip,
    the eraser up +Z (a `pen` grip on the barrel, as the grip solver takes a pen).
  * the paper ball: a sheet crumpled into a faceted ball; `throw = {t, from, to, bounce, floor, flight, spin, seed}`:
    in the air from `from` along an arc, AT `to` ON `t`, off along `bounce` (m/s), down to `floor` and still.
  * the closet seen from inside: walls, a doorway in its front wall (y = 0, the room on -Y), a door hinged on the
    doorway's +X edge that opens outward into the room (`open = [t, dur]`: fully open ON `t`), a shelf across the
    middle at eye height, coats on hangers on two rods to either side of it, close enough to the lens behind the
    shelf (`lens_under`, an 18 mm lens) to frame the doorway. Origin the floor at the middle of the threshold.

Every motion is given on clip seconds and keyed on the prop's `step` grid (`step` poses a second from `step_from`, as
the paper theatre's; 0: every frame)."""
import math

import numpy as np

from . import shell as S

G = 9.81

HAT = {"seat": [0.112, 0.118], "height": 0.10, "flare": 0.07, "bulge": 0.02, "dome": 0.006, "crease": 0.022,
       "pinch": 0.28, "brim": [0.048, 0.062], "curl": 0.075, "dip": 0.004, "card": 0.0025, "band": [0.006, 0.030],
       "holes": [[0.07, -0.035, 0.036, 0.026], [-0.075, -0.02, 0.036, 0.024]], "lip": 0.0035}
HAT_ROLES = {"card": "gold:text:0.25", "band": "love:text:0.35", "lip": "gold:text:0.4"}
BAG = {"size": [0.30, 0.13, 0.40], "pocket": [0.22, 0.045, 0.17], "strap": {"width": 0.045, "spread": 0.085,
       "shoulder": 0.285, "over": 0.21}}
BAG_ROLES = {"body": "pine:text:0.3", "pocket": "pine:text:0.45", "strap": "text:pine:0.3", "loop": "text:pine:0.3"}
DESK = {"top": [0.60, 0.45, 0.022], "top_z": 0.71, "top_y": -0.20, "seat": [0.40, 0.38, 0.03], "seat_z": 0.42,
        "seat_y": 0.24, "tube": 0.011}
DESK_ROLES = {"top": "surface:gold:0.3", "seat": "pine:surface:0.4", "frame": "subtle", "tray": "subtle:text:0.2"}
BOOK = {"page": [0.205, 0.27], "gap": 0.0075, "stack": 0.005, "cover": 0.002, "rule": 0.0071, "rule_w": 0.0006,
        "top_margin": 0.03, "margin": 0.032, "coils": 34, "coil_r": 0.0055, "wire": 0.0006}
BOOK_ROLES = {"paper": "base", "rule": "foam:base:0.5", "margin": "love:base:0.4", "cover": "pine:text:0.3",
              "coil": "subtle", "key": "#20c84a"}
PENCIL_ROLES = {"barrel": "gold", "wood": "gold:base:0.6", "lead": "text", "ferrule": "subtle", "eraser": "rose"}
BALL_ROLES = {"paper": "base"}
CLOSET = {"inside": [1.30, 0.60, 2.30], "door": [0.80, 2.00], "shelf": {"z": 1.30, "y": [0.20, 0.50], "half": 0.16},
          "rod": {"z": 1.80, "y": 0.30, "inner": 0.20}, "coats": 3}
CLOSET_ROLES = {"wall": "overlay:text:0.4", "trim": "surface:text:0.3", "door": "surface:text:0.2",
                "knob": "gold", "shelf": "overlay:text:0.3", "rod": "subtle", "hanger": "gold:text:0.3",
                "coat_a": "pine:text:0.4", "coat_b": "love:text:0.45", "coat_c": "gold:text:0.45"}

HAT_MATS, BAG_MATS, DESK_MATS = tuple(HAT_ROLES), tuple(BAG_ROLES), tuple(DESK_ROLES)
BOOK_MATS, PENCIL_MATS, BALL_MATS, CLOSET_MATS = tuple(BOOK_ROLES), tuple(PENCIL_ROLES), tuple(BALL_ROLES), tuple(CLOSET_ROLES)


class PropError(ValueError):
    pass


def _num(v, what, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PropError(f"{what}: a number, got {v!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise PropError(f"{what}: {v!r} is outside {lo}..{hi}")
    return float(v)


def _vec(v, what, n=3):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise PropError(f"{what}: a list of {n} numbers, got {v!r}")
    return [_num(x, what) for x in v]


def common_options(slots, kind):
    """`on`, `off` (clip seconds: shown in [on, off)), `step`, `step_from`, `size` (a uniform scale of the meshes)."""
    o = {"on": None, "off": None, "step": 0.0, "step_from": 0.0, "size": 1.0}
    for k in ("on", "off"):
        if slots.get(k) is not None:
            o[k] = _num(slots[k], f"{kind}: {k}")
    if "step" in slots:
        o["step"] = _num(slots["step"], f"{kind}: step", 0.0, 240.0)
    if "step_from" in slots:
        o["step_from"] = _num(slots["step_from"], f"{kind}: step_from")
    if "size" in slots:
        o["size"] = _num(slots["size"], f"{kind}: size", 0.1, 5.0)
    return o


def shown(o, t):
    """Per clip second: shown in [on, off)."""
    t = np.asarray(t, float)
    s = np.ones(len(t), bool)
    if o["on"] is not None:
        s &= t >= o["on"] - 1e-9
    if o["off"] is not None:
        s &= t < o["off"] - 1e-9
    return s


def _scaled(meshes, k):
    return meshes if k == 1.0 else [m.apply(np.eye(3) * k) for m in meshes]


def _outward(m):
    return m if m.volume() > 0 else m.flip()


def _sheet(P, mat, closed_u=False, closed_v=False):
    """Quads over a grid of points P (nu, nv, 3), (i, j) -> (i+1, j) -> (i+1, j+1) -> (i, j+1)."""
    P = np.asarray(P, float)
    nu, nv = P.shape[:2]
    idx = np.arange(nu * nv).reshape(nu, nv)
    iu = np.arange(nu if closed_u else nu - 1)
    jv = np.arange(nv if closed_v else nv - 1)
    I, J = np.meshgrid(iu, jv, indexing="ij")
    I1, J1 = (I + 1) % nu, (J + 1) % nv
    Q = np.stack([idx[I, J], idx[I1, J], idx[I1, J1], idx[I, J1]], -1).reshape(-1, 4)
    return S.Mesh(P.reshape(-1, 3), Q, mat=mat)


def spline(P, n):
    """n points along a Catmull-Rom curve through the points P (m, 3), ends included."""
    P = np.asarray(P, float)
    E = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    seg = len(P) - 1
    u = np.linspace(0.0, seg, n)
    i = np.minimum(u.astype(int), seg - 1)
    t = (u - i)[:, None]
    p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def _tube_path(P, r, n=24, sides=10, mat=0, up=(0.0, 0.0, 1.0), aspect=1.0):
    return S.tube(spline(P, n), r, sides=sides, mat=mat, up=up, aspect=aspect)


def _box(size, center, r, mat, rot=None):
    m = S.rounded_box(size, (0.0, 0.0, 0.0), r=r, k=2, mat=mat)
    if rot is not None:
        m = m.apply(S.rot_matrix(*rot))
    return _outward(m.moved(center))


def _lathe(profile, seg, mat, phase=0.0):
    return _outward(S.lathe(profile, seg=seg, mat=mat, phase=phase))


# ===================================================================================================================
# the paper cowboy hat
# ===================================================================================================================
def hat_options(slots):
    o = common_options(slots, "paper_cowboy_hat")
    holes = slots.get("holes", HAT["holes"])
    if not isinstance(holes, (list, tuple)):
        raise PropError("paper_cowboy_hat: holes = [[x, y, rx, ry], ...] on the crown's top, in the hat's frame")
    o["holes"] = [_vec(h, "paper_cowboy_hat: holes", 4) for h in holes]
    for k in ("height", "curl", "dip"):
        o[k] = _num(slots.get(k, HAT[k]), f"paper_cowboy_hat: {k}", 0.0, 0.5)
    o["brim"] = _vec(slots.get("brim", HAT["brim"]), "paper_cowboy_hat: brim", 2)
    o["seat"] = _vec(slots.get("seat", HAT["seat"]), "paper_cowboy_hat: seat", 2)
    cuts = slots.get("cuts", [])
    if not isinstance(cuts, (list, tuple)) or any(not isinstance(c, (list, tuple)) or len(c) not in (6, 7) for c in cuts):
        raise PropError("paper_cowboy_hat: cuts = [[x, y, rx, ry, z0, z1], ...] (an angle in degrees may follow): "
                        "upright elliptic cylinders in the hat's frame cut out of every paper they meet")
    o["cuts"] = [[*_vec(c[:6], "paper_cowboy_hat: cuts", 6), _num(c[6], "paper_cowboy_hat: cuts") if len(c) > 6 else 0.0]
                 for c in cuts]
    o["crown"] = "crown" in slots
    o["collide"] = bool(slots.get("collide", False))
    return o


def brim_colliders(o, name, n=48, radius=0.008):
    """Capsules along the brim (in the hat object's frame), for the ears' sim alone: two from the crown's foot to the
    rolled edge at each of n angles, and a ring along the edge, so an ear's fold lies on the brim and hangs over its
    edge instead of through it."""
    a, b = o["seat"]
    k = o["size"]
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    nx, ny = c / a, s / b
    nl = np.hypot(nx, ny)
    nx, ny = nx / nl, ny / nl
    W = o["brim"][0] * c ** 2 + o["brim"][1] * s ** 2

    def at(u):
        r = -0.004 + (W + 0.004) * u
        z = (o["curl"] * np.abs(c) ** 2.5 - o["dip"] * s ** 2) * u ** 1.6
        return np.stack([a * c + nx * r, b * s + ny * r, z], -1) * k
    P = [at(u) for u in (0.12, 0.55, 1.0)]
    segs = [(P[0][i], P[1][i]) for i in range(n)] + [(P[1][i], P[2][i]) for i in range(n)] + \
        [(P[2][i], P[2][(i + 1) % n]) for i in range(n)]
    return [{"type": "capsule", "object": f"{name}_hat", "a": [round(float(v), 5) for v in p],
             "b": [round(float(v), 5) for v in q], "R": radius * k, "tag": f"{name}:brim", "families": ["ears"]}
            for p, q in segs]


def hat_mats(o):
    """The hat's material roles in the order its meshes index them: HAT_MATS, then `crown` when the crown's wall and
    top are a paper of their own (slot `crown`, its colour)."""
    return HAT_MATS + ("crown",) if o["crown"] else HAT_MATS


def _in_cuts(o, P):
    """[...] bool: the points P (..., 3) inside one of the hat's cuts"""
    P = np.asarray(P, float)
    inside = np.zeros(P.shape[:-1], bool)
    for x, y, rx, ry, z0, z1, deg in o["cuts"]:
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        dx, dy = P[..., 0] - x, P[..., 1] - y
        inside |= (((dx * c + dy * s) / rx) ** 2 + ((dy * c - dx * s) / ry) ** 2 <= 1.0) & \
            (P[..., 2] >= z0) & (P[..., 2] <= z1)
    return inside


def _chains(E):
    """Vertex chains (lists of indices) along the edges E (m, 2): closed ones repeat their first index at the end."""
    adj = {}
    for a, b in E:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen, out = set(), []
    for start in sorted(adj, key=lambda v: (len(adj[v]) != 1, v)):
        nxt = [w for w in adj[start] if (min(start, w), max(start, w)) not in seen]
        if not nxt:
            continue
        chain, v = [start], start
        while True:
            nxt = [w for w in adj[v] if (min(v, w), max(v, w)) not in seen]
            if not nxt:
                break
            w = nxt[0]
            seen.add((min(v, w), max(v, w)))
            chain.append(w)
            v = w
        out.append(chain)
    return out


def _snap(o, P):
    """P (n, 3) with each point inside a cut moved out to the cut's nearest side (its ellipse in plan, or its floor or
    ceiling), so paper trimmed by it ends on a smooth edge"""
    P = P.copy()
    for _ in range(3):                                          # where cuts overlap, out of the next one too
        for x, y, rx, ry, z0, z1, deg in o["cuts"]:
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            dx, dy = P[:, 0] - x, P[:, 1] - y
            u, v = (dx * c + dy * s) / rx, (dy * c - dx * s) / ry
            rho = np.hypot(u, v)
            inside = (rho < 1.0) & (P[:, 2] > z0) & (P[:, 2] < z1)
            side = (1.0 - rho) * min(rx, ry)
            out = inside & (side <= np.minimum(P[:, 2] - z0, z1 - P[:, 2]))
            k = np.where(out, 1.0 / np.maximum(rho, 1e-6), 1.0)
            u, v = u * k, v * k
            P[out, 0] = (x + rx * u * c - ry * v * s)[out]
            P[out, 1] = (y + rx * u * s + ry * v * c)[out]
            down = inside & ~out & (P[:, 2] - z0 <= z1 - P[:, 2])
            P[down, 2] = z0
            P[inside & ~out & ~down, 2] = z1
    return P


def _islands(F, sel):
    """[len(F)] the size of the group of selected faces (sharing corners) each selected face belongs to (0 elsewhere)"""
    idx = np.nonzero(sel)[0]
    parent = {int(i): int(i) for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i in idx:
        for v in F[i]:
            j = first.setdefault(int(v), int(i))
            a, b = find(int(i)), find(j)
            if a != b:
                parent[a] = b
    roots = np.array([find(int(i)) for i in idx])
    _, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    size = np.zeros(len(F), np.int64)
    size[idx] = cnt[inv]
    return size


def _cut(o, m, rim=None):
    """The mesh m less its faces inside a cut, the corners of the faces it trims moved onto its edge, and the cut's
    edges as smoothed paths (only edges both of whose ends are in the vertex mask `rim`: one face of a card solid, so
    its edge is rolled once)."""
    F = m.Q
    gone = _in_cuts(o, m.V[F].mean(1))
    if not gone.any():
        return m, []
    gone &= _islands(F, gone) >= 8                              # a cut that only grazes a sheet leaves it whole
    if not gone.any():
        return m, []
    used = np.zeros(len(m.V), bool)
    used[F[~gone]] = True
    V = m.V.copy()
    V[used] = _snap(o, V[used])
    m = S.Mesh(V, F, mat=int(m.Qm[0]) if len(m.Qm) else 0)
    edges = lambda Q: np.sort(np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2), 1)
    kept = {tuple(e) for e in edges(F[~gone])}
    E = np.array([e for e in {tuple(e) for e in edges(F[gone])} if e in kept], np.int64).reshape(-1, 2)
    if rim is not None:
        E = E[rim[E].all(1)]
    paths = []
    for ch in _chains(E):
        P = m.V[ch]
        closed = len(ch) > 3 and ch[0] == ch[-1]
        P = P[:-1] if closed else P
        if len(P) < 3 or np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 0.015:   # no crumbs of lip
            continue
        for _ in range(3):                                      # the grid's steps smoothed out of the edge
            Pn = (np.roll(P, 1, 0) + 2 * P + np.roll(P, -1, 0)) / 4
            if not closed:
                Pn[[0, -1]] = P[[0, -1]]
            P = Pn
        paths.append((P, closed))
    return S.Mesh(m.V, F[~gone], mat=int(m.Qm[0]) if len(m.Qm) else 0), paths


def _crown_k(o, z):
    H = o["height"]
    return 1.0 + HAT["flare"] * z / H + HAT["bulge"] * np.sin(np.pi * np.clip(z / H, 0.0, 1.0))


def _pinch(o, z, s):
    """The crown's x scale where it is pinched in front (s = sin of the angle round it; front is s < 0), growing to the
    top."""
    return 1.0 - HAT["pinch"] * np.clip(z / o["height"], 0.0, 1.0) ** 1.5 * np.clip(-s, 0.0, 1.0) ** 2


def crown_top(o, x, y):
    """The crown top's height over (x, y) (the hat's frame): a low dome with a crease along y down its middle."""
    a, b = (np.asarray(o["seat"]) * _crown_k(o, o["height"]))
    e = np.clip((np.asarray(x) / a) ** 2 + (np.asarray(y) / b) ** 2, 0.0, 1.0)
    return o["height"] + (1.0 - e) * (HAT["dome"] - HAT["crease"] * np.exp(-(np.asarray(x) / 0.03) ** 2))


def _in_holes(o, x, y, grow=0.0):
    inside = np.zeros(np.shape(x), bool)
    for hx, hy, rx, ry in o["holes"]:
        inside |= ((x - hx) / (rx + grow)) ** 2 + ((y - hy) / (ry + grow)) ** 2 <= 1.0
    return inside


def hat_meshes(o, n=96):
    """[Mesh] of the hat in its frame: the brim (a closed card solid), the crown's wall and its top (open card, the
    holes cut out of the top), the band, a rolled lip round each hole, then one along each cut's edge (the cuts drawn
    finer). Materials: hat_mats(o)."""
    card, band, lip = (HAT_MATS.index(r) for r in ("card", "band", "lip"))
    crown = len(HAT_MATS) if o["crown"] else card
    fine = bool(o["cuts"])
    n = 288 if fine else n
    a, b = o["seat"]
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    nx, ny = c / a, s / b
    nl = np.hypot(nx, ny)
    nx, ny = nx / nl, ny / nl
    t = HAT["card"]
    # brim: per angle a closed profile (bottom out, rolled edge, top back), curling up at the sides (+-x)
    ns = 20 if fine else 10
    u = np.linspace(0.0, 1.0, ns)
    W = o["brim"][0] * c ** 2 + o["brim"][1] * s ** 2
    sec = []
    for i in range(n):
        r = -0.004 + (W[i] + 0.004) * u
        z = (o["curl"] * np.abs(c[i]) ** 2.5 - o["dip"] * s[i] ** 2) * u ** 1.6     # the sides rolled up: a bowl
        prof = [(rr, zz - t / 2) for rr, zz in zip(r, z)] + [(r[-1] + t / 2, z[-1])] + \
               [(rr, zz + t / 2) for rr, zz in zip(r[::-1], z[::-1])]
        sec.append([(a * c[i] + nx[i] * pr, b * s[i] + ny[i] * pr, pz) for pr, pz in prof])
    brim = _outward(_sheet(np.array(sec), card, closed_u=True, closed_v=True))
    # crown wall: rings from the seat up to the top
    zs = np.linspace(0.0, o["height"], 41 if fine else 9)
    ring = np.array([[(a * _crown_k(o, z) * c[i] * _pinch(o, z, s[i]), b * _crown_k(o, z) * s[i], z) for z in zs]
                     for i in range(n)])
    wall = _sheet(ring, crown, closed_u=True)
    wall = wall if np.einsum("ij,ij->", np.cross(wall.V[wall.Q[:, 1]] - wall.V[wall.Q[:, 0]],
                                                    wall.V[wall.Q[:, 3]] - wall.V[wall.Q[:, 0]]),
                             wall.V[wall.Q[:, 0]] * [1, 1, 0]) > 0 else wall.flip()
    # top: polar rings out to the wall's top ring, the cells inside a hole left out
    K = 48 if fine else 24
    at, bt = a * _crown_k(o, o["height"]), b * _crown_k(o, o["height"])
    rho = np.linspace(1.0 / K, 1.0, K)
    X, Y = rho[:, None] * at * (c * _pinch(o, o["height"], s))[None], rho[:, None] * bt * s[None]
    top = _sheet(np.stack([X, Y, crown_top(o, X, Y)], -1), crown, closed_v=True)
    cx, cy = top.V[top.Q][:, :, 0].mean(1), top.V[top.Q][:, :, 1].mean(1)
    keep = ~_in_holes(o, cx, cy)
    top = S.Mesh(top.V, top.Q[keep], mat=crown)
    paths = []
    if fine:
        nv = 2 * ns + 1
        brim, p = _cut(o, brim, rim=np.arange(len(brim.V)) % nv > ns)     # the brim's upper face
        paths += p
        wall, p = _cut(o, wall)
        paths += p
        top, p = _cut(o, top)
        paths += p
    meshes = [brim, wall, top]
    mid = np.zeros((1, 3))
    mid[0, 2] = crown_top(o, 0.0, 0.0)
    if not _in_holes(o, np.zeros(1), np.zeros(1))[0] and not _in_cuts(o, mid)[0]:   # the middle: a fan to the first ring
        V0 = np.concatenate([top.V, [[0.0, 0.0, float(crown_top(o, 0.0, 0.0))]]])
        T = np.stack([np.full(n, len(top.V)), np.arange(n), (np.arange(n) + 1) % n], -1)
        meshes[2] = S.Mesh(V0, top.Q, T, mat=crown)
    # band: a thin solid round the crown's foot, over the wall
    z0, z1 = HAT["band"]
    bsec = []
    for i in range(n):
        pts = []
        for zz, off in ((z0, 0.0005), (z0, 0.0028), (z1, 0.0028), (z1, 0.0005)):
            k = _crown_k(o, zz)
            pts.append((a * k * c[i] * _pinch(o, zz, s[i]) + nx[i] * off, b * k * s[i] + ny[i] * off, zz))
        bsec.append(pts)
    bandm = _outward(_sheet(np.array(bsec), band, closed_u=True, closed_v=True))
    meshes.append(_cut(o, bandm)[0] if fine else bandm)
    # a rolled lip round each hole, on the top
    phi = np.linspace(0.0, 2 * np.pi, 40, endpoint=False)
    for hx, hy, rx, ry in o["holes"]:
        px, py = hx + rx * np.cos(phi), hy + ry * np.sin(phi)
        path = np.stack([px, py, crown_top(o, px, py) + 0.0006], -1)
        meshes.append(S.tube(path, HAT["lip"], sides=8, closed=True, mat=lip))
    for path, closed in paths:                                  # and along each cut's edge
        meshes.append(S.tube(path, HAT["lip"], sides=8, closed=closed, mat=lip))
    return _scaled(meshes, o["size"])


def hat_card(name, o, roles):
    k = o["size"]
    a, b = o["seat"]
    top = float(crown_top(o, 0.0, 0.0))
    anchors = [{"name": "seat", "point": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, 1.0], "normal": [0.0, -1.0, 0.0]},
               {"name": "crown", "point": [0.0, 0.0, round(k * top, 4)], "dir": [0.0, 0.0, 1.0]},
               {"name": "post", "point": [0.0, 0.0, round(k * (top - HAT["card"]), 4)], "dir": [0.0, 0.0, -1.0]},
               {"name": "brim_front", "point": [0.0, round(-k * (b + o["brim"][1]), 4), 0.0], "dir": [0.0, -1.0, 0.0]}]
    for i, (hx, hy, _rx, _ry) in enumerate(o["holes"]):
        anchors.append({"name": f"ear_{i}", "point": [round(k * hx, 4), round(k * hy, 4),
                                                      round(k * float(crown_top(o, hx, hy)), 4)], "dir": [0.0, 0.0, 1.0]})
    wx, wy = k * (a + o["brim"][0]), k * (b + o["brim"][1])
    return {"size": [round(2 * wx, 4), round(2 * wy, 4), round(k * (top + 0.01), 4)], "origin": "keep", "front": "-Y",
            "blocks": False, "colliders": brim_colliders(o, name) if o["collide"] else [], "slots": dict(roles),
            "use": {"anchor": anchors, "look": [{"name": "crown", "point": [0.0, 0.0, round(k * top, 4)]}]},
            "hat": {"seat": [round(k * a, 4), round(k * b, 4)], "height": round(k * top, 4), "on": o["on"],
                    "off": o["off"]}}


# ===================================================================================================================
# the backpack
# ===================================================================================================================
def bag_options(slots):
    o = common_options(slots, "backpack")
    st = dict(BAG["strap"])
    st.update(slots.get("fit") or {})
    o["strap"] = {k: _num(v, f"backpack: fit.{k}", 0.0, 1.0) for k, v in st.items()}
    o["straps"] = str(slots.get("straps", "worn"))
    if o["straps"] not in ("worn", "loose"):
        raise PropError("backpack: straps = \"worn\" (over a wearer's shoulders) or \"loose\" (flat down its back)")
    o["path"] = None
    if slots.get("strap_path") is not None:
        rows = slots["strap_path"]
        if o["straps"] != "worn" or not isinstance(rows, (list, tuple)) or len(rows) < 3:
            raise PropError("backpack: strap_path = [[x, y, z, nx, ny, nz], ...] (three or more points on the wearer) "
                            "goes with worn straps")
        a = np.asarray([_vec(r, "backpack: strap_path row", 6) for r in rows], float)
        n = np.linalg.norm(a[:, 3:], axis=1)
        if not (n > 1e-6).all():
            raise PropError("backpack: strap_path: every normal needs a length")
        o["path"] = (a[:, :3], a[:, 3:] / n[:, None])
    o["drop"] = None
    if slots.get("drop") is not None:
        t, h = _vec(slots["drop"], "backpack: drop = [t, h]", 2)
        o["drop"] = (t, max(h, 0.0))
    return o


def strap_path(o, side):
    """A shoulder strap's centre line (bag frame), `side` +1 (+x) or -1: up from the panel's top over the shoulder,
    down the chest and back under the arm into the bag's bottom corner."""
    w, d, h = BAG["size"]
    st = o["strap"]
    sx, top, over = st["spread"] * side, st["shoulder"], st["over"]
    if o["straps"] == "loose":
        return np.asarray([(0.075 * side, -0.004, h / 2 - 0.03), (0.09 * side, -0.025, h / 2 - 0.10),
                           (0.11 * side, -0.03, -0.02), (0.12 * side, -0.012, -h / 2 + 0.06),
                           (side * (w / 2 - 0.03), 0.004, -h / 2 + 0.02)], float)
    P = [(0.075 * side, -0.004, h / 2 - 0.03), (sx, -0.02, top - 0.04), (sx, -0.42 * over, top),
         (sx * 1.05, -0.92 * over, top - 0.07), (sx * 1.15, -over, top - 0.20), (side * (w / 2 - 0.01), -0.55 * over, -0.02),
         (side * (w / 2 - 0.015), -0.012, -h / 2 + 0.06), (side * (w / 2 - 0.03), 0.004, -h / 2 + 0.02)]
    return np.asarray(P, float)


def _band(P, N, width, thick, mat):
    """A flat band along the points P lying on a surface whose outward normals are N (one per point): `width` across,
    `thick` out from the surface, closed (its ends capped)."""
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    N = N - T * np.sum(N * T, axis=1)[:, None]
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    A = np.cross(N, T)
    rails = [P - A * width / 2, P + A * width / 2, P + A * width / 2 + N * thick, P - A * width / 2 + N * thick]
    V = np.concatenate(rails)
    i = np.arange(n - 1)
    Q = [np.stack([a * n + i, b * n + i, b * n + i + 1, a * n + i + 1], 1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    Q.append(np.array([[0, 3 * n, 2 * n, n], [n - 1, 2 * n - 1, 3 * n - 1, 4 * n - 1]]))
    return _outward(S.Mesh(V, np.concatenate(Q), mat=mat))


def bag_strap_meshes(o):
    """The fitted straps (`strap_path`; none otherwise): their own object, so the bag's bounds are the bag's."""
    if o["path"] is None:
        return []
    strap = BAG_MATS.index("strap")
    P, N = o["path"]
    P, N = spline(P, 64), spline(N, 64)
    out = []
    for side in (1.0, -1.0):
        m = np.array([side, 1.0, 1.0])
        out.append(_band(P * m, N * m, o["strap"]["width"], 0.004, strap))
    return out


def bag_meshes(o):
    body, pocket, strap, loop = (BAG_MATS.index(r) for r in BAG_MATS)
    w, d, h = BAG["size"]
    pw, pd, ph = BAG["pocket"]
    out = [_box((w, d, h), (0.0, d / 2, 0.0), 0.05, body),
           _box((pw, pd, ph), (0.0, d + pd / 2 - 0.012, -h / 2 + ph / 2 + 0.04), 0.02, pocket),
           _tube_path([(-0.035, 0.03, h / 2 - 0.01), (0.0, 0.03, h / 2 + 0.035), (0.035, 0.03, h / 2 - 0.01)], 0.006,
                      n=16, sides=8, mat=loop, up=(0.0, 1.0, 0.0), aspect=0.4)]
    sw = o["strap"]["width"]
    for side in (1, -1):
        if o["path"] is None:
            out.append(_tube_path(strap_path(o, side), sw / 2, n=48, sides=10, mat=strap, up=(1.0, 0.0, 0.0),
                                  aspect=0.16))
    return _scaled(out, o["size"])


def bag_fall(o):
    """Seconds the drop falls (from `h` up to the floor)."""
    return math.sqrt(2.0 * o["drop"][1] / G) if o["drop"] else 0.0


def bag_motion(o, t):
    """Per clip second (the bag body's offset from the root, its rotation about X in degrees, shown): falling upright
    from `h` (its bottom `h` over the floor), landing ON `t`, then tipping over its bottom back edge onto its back in
    0.3 s, settling with a small rebound. Without `drop`: still, upright on its own origin."""
    t = np.asarray(t, float)
    n = len(t)
    loc, rx, vis = np.zeros((n, 3)), np.zeros(n), shown(o, t)
    if o["drop"] is None:
        return loc, rx, vis
    td, h = o["drop"]
    half = BAG["size"][2] / 2
    t0 = td - bag_fall(o)
    vis &= t >= t0 - 1e-9
    fall = np.clip(t - t0, 0.0, td - t0)
    z_bottom = np.maximum(h - 0.5 * G * fall ** 2, 0.0)
    tip = np.clip((t - td) / 0.3, 0.0, 1.0)
    ang = 90.0 * tip ** 2 - 6.0 * np.sin(np.pi * np.clip((t - td - 0.3) / 0.2, 0.0, 1.0))
    a = np.radians(ang)
    # turn about the bottom back edge (y = 0, z = -half in the bag's frame), which stays on the floor; lying, the
    # loose straps under its back lift it a little
    loc[:, 1] = -half * np.sin(a)
    loc[:, 2] = z_bottom + half * np.cos(a) + 0.03 * np.sin(a)
    rx[:] = ang
    return loc, rx, vis


def bag_card(name, o, roles):
    w, d, h = (np.asarray(BAG["size"]) * o["size"]).tolist()
    k = o["size"]
    anchors = [{"name": "handle", "point": [0.0, round(0.03 * k, 4), round(h / 2 + 0.03 * k, 4)], "dir": [0.0, 0.0, 1.0]},
               {"name": "bottom", "point": [0.0, round(d / 2, 4), round(-h / 2, 4)], "dir": [0.0, 0.0, -1.0]}]
    for side, nm in ((1, "strap_L"), (-1, "strap_R")):
        if o["path"] is None:
            p = strap_path(o, side)[2] * k
        else:                                     # a fitted strap's top: its highest point, on the shoulder
            p = o["path"][0][int(np.argmax(o["path"][0][:, 2]))] * np.array([side, 1.0, 1.0])
        anchors.append({"name": nm, "point": [round(float(v), 4) for v in p], "dir": [0.0, 0.0, 1.0]})
    card = {"size": [round(w, 4), round(d + 0.03 * k, 4), round(h, 4)], "origin": "keep", "front": "-Y",
            "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"anchor": anchors, "grip": [{"name": "handle", "type": "pinch", "center": anchors[0]["point"],
                                                 "axis": [1.0, 0.0, 0.0]}],
                    "look": [{"name": "bag", "point": [0.0, round(d / 2, 4), 0.0]}]},
            "bag": {"on": o["on"], "off": o["off"], "drop": list(o["drop"]) if o["drop"] else None}}
    if o["drop"]:
        card["bag"]["leaves_hand"] = round(o["drop"][0] - bag_fall(o), 4)
    return card


# ===================================================================================================================
# the school desk
# ===================================================================================================================
def desk_meshes():
    top, seat, frame, tray = (DESK_MATS.index(r) for r in DESK_MATS)
    D = DESK
    tw, td, tt = D["top"]
    sw, sd, st = D["seat"]
    r = D["tube"]
    out = [_box((tw, td, tt), (0.0, D["top_y"], D["top_z"] - tt / 2), 0.008, top),
           _box((sw, sd, st), (0.0, D["seat_y"], D["seat_z"] - st / 2), 0.012, seat),
           _box((0.38, 0.026, 0.21), (0.0, 0.46, 0.68), 0.011, seat, rot=(-10.0, 0.0, 0.0)),
           _box((0.48, 0.30, 0.04), (0.0, D["top_y"] - 0.02, D["top_z"] - 0.08), 0.008, tray)]
    for x in (0.21, -0.21):     # a runner each side: up the front leg, along the floor, up into the seat
        P = [(x, -0.36, D["top_z"] - tt), (x, -0.375, 0.30), (x, -0.39, 0.05), (x, -0.34, r), (x, 0.0, r),
             (x, 0.38, r), (x, 0.425, 0.05), (0.9 * x, 0.42, D["seat_z"] - st)]
        out.append(_tube_path(P, r, n=40, sides=10, mat=frame))
        out.append(S.tube(np.array([(0.9 * x, 0.06, r), (0.9 * x, 0.06, D["seat_z"] - st)]), r, sides=10, mat=frame))
        out.append(S.tube(np.array([(0.9 * x, 0.06, D["seat_z"] - st - r), (0.9 * x, 0.42, D["seat_z"] - st - r)]),
                          r, sides=10, mat=frame))
        out.append(_tube_path([(0.8 * x, 0.42, D["seat_z"]), (0.78 * x, 0.44, 0.56), (0.78 * x, 0.455, 0.70)], r * 0.9,
                              n=12, sides=10, mat=frame))
    out.append(S.tube(np.array([(-0.21, -0.36, D["top_z"] - 0.06), (0.21, -0.36, D["top_z"] - 0.06)]), r, sides=10,
                      mat=frame))
    out.append(_tube_path([(-0.19, 0.08, D["seat_z"] - st), (-0.24, 0.0, 0.56), (-0.25, -0.06, D["top_z"] - tt)], r,
                          n=16, sides=10, mat=frame))      # the top's arm on the sitter's right
    return out


def desk_card(name, roles):
    D = DESK
    return {"size": [0.62, 1.0, D["top_z"]], "origin": "keep", "front": "-Y", "slots": dict(roles),
            "colliders": [],
            "use": {"sit": [{"name": "seat", "hip": [0.0, 0.27, round(D["seat_z"] + 0.08, 4)], "seat_z": D["seat_z"],
                             "facing": [0.0, -1.0, 0.0], "pelvis_deg": 6, "back_deg": 0}],
                    "feet": [{"name": "seat", "L": [0.09, -0.06, None], "R": [-0.09, -0.06, None], "floor_z": 0.0}],
                    "rest": [{"name": "top", "type": "plane", "center": [0.0, D["top_y"], D["top_z"]],
                              "normal": [0.0, 0.0, 1.0], "size": D["top"][:2]}],
                    "surface": [{"name": "top", "center": [0.0, D["top_y"], D["top_z"]], "normal": [0.0, 0.0, 1.0],
                                 "up": [0.0, -1.0, 0.0], "size": D["top"][:2]}],
                    "anchor": [{"name": "notebook", "point": [0.0, -0.05, D["top_z"]], "dir": [0.0, 1.0, 0.0]},
                               {"name": "seat", "point": [0.0, D["seat_y"], D["seat_z"]], "dir": [0.0, 0.0, 1.0]}],
                    "look": [{"name": "top", "point": [0.0, D["top_y"], D["top_z"]]}]}}


# ===================================================================================================================
# the spiral notebook
# ===================================================================================================================
def book_meshes(key=False):
    """{part: [Mesh]}: `book` (cover, page stacks, rules, coil) and `key` (the right page's card, empty unless `key`)."""
    paper, rule, margin, cover, coil, keym = (BOOK_MATS.index(r) for r in BOOK_MATS)
    B = BOOK
    pw, ph = B["page"]
    g, sk, cv = B["gap"], B["stack"], B["cover"]
    z_top = cv + sk
    out = [_box((2 * pw + 2 * g + 0.006, ph + 0.006, cv), (0.0, ph / 2, cv / 2), 0.0009, cover)]
    for sx in (-1, 1):
        out.append(_box((pw, ph, sk), (sx * (g + pw / 2), ph / 2, cv + sk / 2), 0.0012, paper))
    zr = z_top + 0.00015
    pages = (-1,) if key else (-1, 1)
    for sx in pages:
        x0, x1 = (g, g + pw) if sx > 0 else (-g - pw, -g)
        for y in np.arange(B["top_margin"], ph - 0.01, B["rule"]):
            yy = ph - y
            out.append(S.Mesh([(x0 + 0.002, yy - B["rule_w"] / 2, zr), (x1 - 0.002, yy - B["rule_w"] / 2, zr),
                               (x1 - 0.002, yy + B["rule_w"] / 2, zr), (x0 + 0.002, yy + B["rule_w"] / 2, zr)],
                              [(0, 1, 2, 3)], mat=rule))
        xm = (x0 + B["margin"]) if sx > 0 else (x0 + B["margin"])
        out.append(S.Mesh([(xm - 0.0004, 0.002, zr + 0.00005), (xm + 0.0004, 0.002, zr + 0.00005),
                           (xm + 0.0004, ph - 0.002, zr + 0.00005), (xm - 0.0004, ph - 0.002, zr + 0.00005)],
                          [(0, 1, 2, 3)], mat=margin))
    n = B["coils"] * 20
    a = np.linspace(0.0, 2 * np.pi * B["coils"], n)
    y = np.linspace(0.006, ph - 0.006, n)
    R = B["coil_r"]
    helix = np.stack([R * np.cos(a) * 1.25, y + 0.0, z_top - 0.0005 + R * np.sin(a) * 0.9], -1)
    out.append(S.tube(helix, B["wire"], sides=6, mat=coil))
    keyed = []
    if key:
        nx, ny = 4, 6
        X, Y = np.meshgrid(np.linspace(g + 0.001, g + pw - 0.001, nx), np.linspace(0.001, ph - 0.001, ny), indexing="ij")
        keyed.append(_sheet(np.stack([X, Y, np.full_like(X, zr)], -1), keym))
    return {"book": out, "key": keyed}


def book_card(name, key, roles):
    B = BOOK
    pw, ph = B["page"]
    z = B["cover"] + B["stack"] + 0.00015
    cx = B["gap"] + pw / 2
    surf = [{"name": nm, "center": [round(sx * cx, 4), round(ph / 2, 4), round(z, 5)], "normal": [0.0, 0.0, 1.0],
             "up": [0.0, 1.0, 0.0], "size": [round(pw - 0.004, 4), round(ph - 0.004, 4)]}
            for nm, sx in (("page_L", -1), ("page_R", 1))]
    return {"size": [round(2 * pw + 2 * B["gap"] + 0.006, 4), round(ph + 0.006, 4), round(z + 0.006, 4)],
            "origin": "keep", "front": "-Y", "flat": True, "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"surface": surf,
                    "anchor": [{"name": s["name"], "point": s["center"], "dir": [0.0, 0.0, 1.0]} for s in surf],
                    "rest": [{"name": "pages", "type": "plane", "center": [0.0, round(ph / 2, 4), round(z, 5)],
                              "normal": [0.0, 0.0, 1.0], "size": [round(2 * pw, 4), round(ph, 4)]}],
                    "look": [{"name": "page_R", "point": surf[1]["center"]}]},
            "notebook": {"key": bool(key), "key_object": f"{name}_page_key" if key else None}}


# ===================================================================================================================
# the pencil
# ===================================================================================================================
def pencil_meshes():
    """[Mesh] of the pencil in its frame: the tip at the origin, the eraser up +Z."""
    barrel, wood, lead, ferrule, eraser = (PENCIL_MATS.index(r) for r in PENCIL_MATS)
    R = 0.0037
    out = [_lathe([(0.0, -0.030), (0.0011, -0.0245), (0.00115, -0.024)], 12, lead),
           _lathe([(0.00115, -0.024), (R * 0.97, -0.006), (R * 0.98, -0.0058)], 6, wood, phase=np.pi / 6),
           _lathe([(R * 0.98, -0.0058), (R, -0.0052), (R, 0.122), (R * 0.6, 0.1222)], 6, barrel, phase=np.pi / 6),
           _lathe([(0.0039, 0.1215), (0.0041, 0.1225), (0.0041, 0.1335), (0.0036, 0.134)], 16, ferrule),
           _lathe([(0.0035, 0.134), (0.0035, 0.1425), (0.0029, 0.1448), (0.0, 0.1452)], 16, eraser)]
    return [m.moved((0.0, 0.0, 0.03)) for m in out]


PENCIL_LEN = 0.1752


def pencil_card(name, roles):
    """Its grip is a `pen` (the grip solver's: origin at the nib, +Z toward the cap), held on the barrel."""
    prof = [[0.0, 0.0], [0.0055, 0.0011], [0.024, 0.0036], [0.152, 0.0037], [0.163, 0.0041], [PENCIL_LEN, 0.0035]]
    return {"size": [0.009, 0.009, PENCIL_LEN], "origin": "keep", "front": "-Y", "blocks": False, "colliders": [],
            "slots": dict(roles),
            "use": {"grip": [{"name": "barrel", "type": "pen", "length": PENCIL_LEN, "radius": prof, "tip": 0.024,
                              "nib_offset": [0.0, 0.0, 0.0], "object": f"{name}_pencil"}],
                    "anchor": [{"name": "tip", "point": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, -1.0]},
                               {"name": "eraser", "point": [0.0, 0.0, PENCIL_LEN], "dir": [0.0, 0.0, 1.0]}],
                    "look": [{"name": "tip", "point": [0.0, 0.0, 0.0]}]}}


# ===================================================================================================================
# the paper ball
# ===================================================================================================================
def ball_options(slots):
    o = common_options(slots, "paper_ball")
    o["radius"] = _num(slots.get("radius", 0.03), "paper_ball: radius", 0.005, 0.2)
    o["seed"] = int(_num(slots.get("seed", 1), "paper_ball: seed", 0, 1e6))
    th = slots.get("throw")
    o["throw"] = None
    if th is not None:
        if not isinstance(th, dict) or not {"t", "from", "to"} <= set(th):
            raise PropError("paper_ball: throw = {t, from, to, bounce, floor, flight, spin}")
        o["throw"] = {"t": _num(th["t"], "paper_ball: throw.t"),
                      "from": np.array(_vec(th["from"], "paper_ball: throw.from")),
                      "to": np.array(_vec(th["to"], "paper_ball: throw.to")),
                      "bounce": np.array(_vec(th.get("bounce", [0.0, 0.6, 0.8]), "paper_ball: throw.bounce")),
                      "floor": _num(th.get("floor", 0.0), "paper_ball: throw.floor"),
                      "flight": _num(th.get("flight", 0.45), "paper_ball: throw.flight", 0.05, 5.0),
                      "spin": _num(th.get("spin", 9.0), "paper_ball: throw.spin", 0.0, 100.0)}
    return o


def ball_meshes(o):
    """A crumpled ball: a sphere cut flat by random planes (the facets of the creases), dented here and there."""
    rng = np.random.default_rng(o["seed"])
    R = o["radius"]
    prof = np.stack([np.sin(np.linspace(0, np.pi, 13)), -np.cos(np.linspace(0, np.pi, 13))], -1)
    m = _lathe(prof, 18, 0)
    d = m.V / np.maximum(np.linalg.norm(m.V, axis=1, keepdims=True), 1e-9)
    N = rng.normal(size=(26, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    dist = rng.uniform(0.80, 0.97, 26)
    cosv = d @ N.T
    r = np.min(np.where(cosv > 1e-3, dist[None] / np.maximum(cosv, 1e-3), 1.2), axis=1)
    r = np.clip(r, 0.72, 1.06)
    for c in N[:5]:
        r *= 1.0 - 0.10 * np.clip(d @ (-c), 0.0, 1.0) ** 6
    m.V = d * (R * r)[:, None]
    return [m]


def ball_motion(o, t):
    """Per clip second (position in the prop's frame (n, 3), rotation XYZ in radians (n, 3), shown): along a throw's arc
    from `from` (`flight` s before `t`) to `to` ON `t`, off along `bounce` under gravity down to `floor` (its radius
    over it), one small rebound, a short roll, still. Without `throw`: at the origin."""
    t = np.asarray(t, float)
    n = len(t)
    vis = shown(o, t)
    if o["throw"] is None:
        return np.zeros((n, 3)), np.zeros((n, 3)), vis
    th = o["throw"]
    g = np.array([0.0, 0.0, -G])
    T = th["flight"]
    v0 = (th["to"] - th["from"] - 0.5 * g * T * T) / T
    zf = th["floor"] + o["radius"] * 0.85
    vb = th["bounce"]
    # after the hit: fall to the floor
    a, b, c = 0.5 * g[2], vb[2], th["to"][2] - zf
    t1 = (-b - math.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)
    land = th["to"] + vb * t1 + 0.5 * g * t1 * t1
    vh = vb * np.array([1.0, 1.0, 0.0]) * 0.45
    up = 0.3 * abs(vb[2] + g[2] * t1)
    t2 = 2 * up / G                                     # the rebound's hop
    pos = np.zeros((n, 3))
    s = t - (th["t"] - T)
    before = s < T
    pos[before] = th["from"] + v0 * np.maximum(s[before], 0.0)[:, None] + 0.5 * g * np.maximum(s[before], 0.0)[:, None] ** 2
    u = t - th["t"]
    air = (~before) & (u < t1)
    pos[air] = th["to"] + vb * u[air][:, None] + 0.5 * g * u[air][:, None] ** 2
    w = u - t1
    hop = (~before) & (~air) & (w < t2)
    pos[hop] = land + vh * w[hop][:, None] + np.array([0.0, 0.0, 1.0]) * (up * w[hop] - 0.5 * G * w[hop] ** 2)[:, None]
    rest = (~before) & (~air) & (~hop)
    roll = 0.25
    q = np.clip(w[rest] - t2, 0.0, roll)
    end = land + vh * t2
    pos[rest] = end + (vh * 0.6)[None] * (q - q * q / (2 * roll))[:, None]
    pos[:, 2] = np.where(rest | hop, np.maximum(pos[:, 2], zf), pos[:, 2])
    pos[rest, 2] = zf
    rng = np.random.default_rng(o["seed"] + 7)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    spin_t = np.clip(t - (th["t"] - T), 0.0, T + t1 + t2 + roll)
    rot = axis[None] * (th["spin"] * spin_t)[:, None]
    vis &= t >= th["t"] - T - 1e-9
    return pos, rot, vis


def ball_card(name, o, roles):
    R = o["radius"] * o["size"]
    return {"size": [round(2 * R, 4)] * 3, "origin": "keep", "front": "-Y", "blocks": False, "colliders": [],
            "slots": dict(roles), "use": {"look": [{"name": "ball", "point": [0.0, 0.0, 0.0]}]},
            "ball": {"radius": round(R, 4), "throw_t": o["throw"]["t"] if o["throw"] else None,
                     "sets_off": round(o["throw"]["t"] - o["throw"]["flight"], 4) if o["throw"] else None}}


# ===================================================================================================================
# the closet seen from inside
# ===================================================================================================================
def closet_options(slots):
    o = common_options(slots, "closet_interior")
    o["open"] = None
    if slots.get("open") is not None:
        t, dur = _vec(slots["open"], "closet_interior: open = [t, dur]", 2)
        o["open"] = (t, max(dur, 0.05))
    o["angle"] = _num(slots.get("angle", 100.0), "closet_interior: angle", 0.0, 170.0)
    return o


def door_angle(o, t):
    """The door's opening in degrees per clip second: shut until `t - dur`, eased out to `angle` ON `t`, a small
    swing back after."""
    t = np.asarray(t, float)
    if o["open"] is None:
        return np.zeros(len(t))
    t1, dur = o["open"]
    u = np.clip((t - (t1 - dur)) / dur, 0.0, 1.0)
    ease = 1.0 - (1.0 - u) ** 2
    after = np.clip((t - t1) / 0.4, 0.0, 1.0)
    return o["angle"] * ease - 6.0 * np.sin(np.pi * after) * (after > 0)


def _coat(x, y, mat, length, yaw, hanger_mat, rod_z):
    zs = np.array([0.0, -0.03, -0.07, -0.12, -0.45, -0.80 * length, -length])
    hw = np.array([0.05, 0.17, 0.215, 0.22, 0.21, 0.225, 0.235])
    hd = np.array([0.03, 0.07, 0.085, 0.09, 0.085, 0.075, 0.07])
    phi = np.linspace(0.0, 2 * np.pi, 20, endpoint=False)
    top = rod_z - 0.06
    sec = np.array([np.stack([hd[i] * np.cos(phi), hw[i] * np.sin(phi), np.full(20, top + zs[i])], -1)
                    for i in range(len(zs))])
    body = _outward(S.skin(sec[::-1], caps=(True, True), mat=mat))
    hook = S.tube(np.array([(0.0, 0.0, top + 0.01), (0.0, 0.0, rod_z + 0.012), (0.0, 0.018, rod_z + 0.03),
                            (0.0, 0.03, rod_z + 0.012)]), 0.0025, sides=6, mat=hanger_mat)
    bar = S.tube(np.array([(0.0, -0.20, top - 0.04), (0.0, 0.0, top + 0.01), (0.0, 0.20, top - 0.04)]), 0.005,
                 sides=8, mat=hanger_mat)
    R = S.rot_matrix(0.0, 0.0, yaw)
    return [m.apply(R, (x, y, 0.0)) for m in (body, hook, bar)]


def closet_meshes(o, seed=3):
    """{part: [Mesh]}: `walls` (walls, floor, ceiling, the doorway's casing: flat panels of a room), `room` (the shelf,
    the rods, the coats on their hangers) and `door` (the door in its own frame: the hinge at its origin, closed along
    -X)."""
    M = {r: CLOSET_MATS.index(r) for r in CLOSET_MATS}
    w, d, h = CLOSET["inside"]
    dw, dh = CLOSET["door"]
    T = 0.03
    hw = w / 2
    room = [_box((w + 2 * T, d + T, T), (0.0, d / 2 - T / 2, -T / 2), 0.004, M["wall"]),                 # floor
            _box((w + 2 * T, d + T, T), (0.0, d / 2 - T / 2, h + T / 2), 0.004, M["wall"]),              # ceiling
            _box((T, d + 0.10, h), (hw + T / 2, d / 2 - 0.05, h / 2), 0.004, M["wall"]),
            _box((T, d + 0.10, h), (-hw - T / 2, d / 2 - 0.05, h / 2), 0.004, M["wall"]),
            _box((w + 2 * T, T, h), (0.0, d + T / 2, h / 2), 0.004, M["wall"]),                          # back
            _box((hw - dw / 2, 0.10, h), ((hw + dw / 2) / 2, -0.05, h / 2), 0.004, M["wall"]),            # front, beside
            _box((hw - dw / 2, 0.10, h), (-(hw + dw / 2) / 2, -0.05, h / 2), 0.004, M["wall"]),
            _box((dw, 0.10, h - dh), (0.0, -0.05, dh + (h - dh) / 2), 0.004, M["wall"])]                   # header
    for sx in (1, -1):                                                                                     # casing
        room.append(_box((0.06, 0.018, dh + 0.06), (sx * (dw / 2 + 0.03), 0.009, (dh + 0.06) / 2), 0.004, M["trim"]))
    room.append(_box((dw + 0.12, 0.018, 0.06), (0.0, 0.009, dh + 0.03), 0.004, M["trim"]))
    walls, room = room, []
    sh = CLOSET["shelf"]
    y0, y1 = sh["y"]
    room.append(_box((2 * sh["half"], y1 - y0, 0.025), (0.0, (y0 + y1) / 2, sh["z"] - 0.0125), 0.004, M["shelf"]))
    for sx in (1, -1):
        room.append(_box((0.02, y1 - y0 - 0.02, 0.09), (sx * (sh["half"] - 0.03), (y0 + y1) / 2, sh["z"] - 0.07),
                         0.004, M["shelf"]))
    rod = CLOSET["rod"]
    rng = np.random.default_rng(seed)
    coats = ("coat_a", "coat_b", "coat_c")
    for sx in (1, -1):
        room.append(S.tube(np.array([(sx * hw, rod["y"], rod["z"]), (sx * rod["inner"], rod["y"], rod["z"])]), 0.012,
                           sides=12, mat=M["rod"]))
        for i in range(CLOSET["coats"]):
            x = sx * (rod["inner"] + 0.10 + i * (hw - rod["inner"] - 0.16) / max(CLOSET["coats"] - 1, 1))
            room += _coat(x, rod["y"], M[coats[(i + (sx > 0)) % 3]], rng.uniform(0.85, 1.05),
                          -sx * 30.0 + rng.uniform(-8, 8), M["hanger"], rod["z"])     # turned toward the doorway
    door = [_box((dw - 0.01, 0.035, dh - 0.01), (-(dw - 0.01) / 2, 0.0175, (dh - 0.01) / 2 + 0.005), 0.004, M["door"])]
    a = np.linspace(0.0, np.pi, 9)
    knob = _lathe(np.stack([0.022 * np.sin(a), -0.022 * np.cos(a)], -1), 12, M["knob"])
    for yy in (-0.025, 0.06):                                    # a knob each side, near the free edge
        door.append(knob.moved((-(dw - 0.08), yy, 0.95)))
    return {"walls": walls, "room": room, "door": door}


def closet_hinge():
    dw = CLOSET["door"][0]
    return (dw / 2 - 0.005, -0.10, 0.0)


def closet_card(name, o, roles):
    w, d, h = CLOSET["inside"]
    dw, dh = CLOSET["door"]
    hx, hy, _ = closet_hinge()
    sh = CLOSET["shelf"]
    return {"size": [round(w + 0.06, 4), round(d + 0.13, 4), round(h + 0.06, 4)], "origin": "keep", "front": "-Y",
            "slots": dict(roles), "colliders": [],
            "use": {"anchor": [{"name": "hinge", "point": [hx, hy, 0.0], "dir": [0.0, 0.0, 1.0]},
                               {"name": "handle", "point": [round(hx - (dw - 0.08), 4), round(hy - 0.025, 4), 0.95],
                                "dir": [0.0, -1.0, 0.0], "object": f"{name}_door"},
                               {"name": "shelf", "point": [0.0, round(sum(sh["y"]) / 2, 4), sh["z"]],
                                "dir": [0.0, 0.0, 1.0]},
                               {"name": "stand", "point": [0.0, -0.25, 0.0], "dir": [0.0, 1.0, 0.0]},
                               {"name": "stand_open", "point": [-0.15, -0.72, 0.0], "dir": [0.0, 1.0, 0.0]},
                               {"name": "lens_under", "point": [0.0, 0.58, 1.12],
                                "dir": [0.0, -1.0, 0.0]},
                               {"name": "lens_over", "point": [0.0, 0.50, 1.50], "dir": [0.0, -1.0, 0.0]}],
                    "rest": [{"name": "shelf", "type": "plane", "center": [0.0, round(sum(sh["y"]) / 2, 4), sh["z"]],
                              "normal": [0.0, 0.0, 1.0], "size": [2 * sh["half"], round(sh["y"][1] - sh["y"][0], 4)]}],
                    "look": [{"name": "doorway", "point": [0.0, 0.0, round(dh / 2, 4)]}]},
            "door": {"object": f"{name}_door", "open": list(o["open"]) if o["open"] else None, "angle": o["angle"],
                     "size": [dw, dh]}}
