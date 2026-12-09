"""Hair geometry (bpy-free, numpy only): polyline helpers, swept clumps ("strips") and a mesh accumulator.

A strip is one clump of hair, a thin lens-shaped shell swept along a centreline: rings of 2 * k - 2 vertices (k on the
outer arc, k - 2 on the inner arc, edge vertices shared), a pointed / rounded / blunt tip, optionally a closed root.
Frames follow the centreline with an outward hint N (the width direction is B = T x N), so a clump hugs the head when
N is the radial direction. All lengths are metres, model space."""
from dataclasses import dataclass, field

import numpy as np

from ..part import Mesh


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------- polylines
def arclen(P):
    """Cumulative arc length of a polyline (m,3) -> (m,), starting at 0."""
    P = np.asarray(P, float)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def resample(P, n, s_query=None):
    """n points evenly spaced in arc length along the polyline P (or at the arc positions s_query)."""
    P = np.asarray(P, float)
    s = arclen(P)
    q = np.linspace(0.0, s[-1], n) if s_query is None else np.asarray(s_query, float)
    return np.stack([np.interp(q, s, P[:, k]) for k in range(3)], -1)


def smooth_polyline(P, iters=2, keep=(True, True)):
    """Laplacian smoothing of the interior points (ends kept unless keep says otherwise)."""
    P = np.array(P, float)
    for _ in range(iters):
        Q = P.copy()
        Q[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
        if not keep[0]:
            Q[0] = 0.75 * P[0] + 0.25 * P[1]
        if not keep[1]:
            Q[-1] = 0.75 * P[-1] + 0.25 * P[-2]
        P = Q
    return P


def spline(C, n=60, alpha=0.5):
    """Centripetal Catmull-Rom spline through the control points C (k,3) -> n points evenly spaced in arc length."""
    C = np.asarray(C, float)
    if len(C) < 3:
        return resample(C, n)
    P = np.vstack([2 * C[0] - C[1], C, 2 * C[-1] - C[-2]])
    out = []
    dense = 24
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** alpha
        t = np.linspace(t1, t2, dense, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(C[-1][None, :])
    return resample(np.concatenate(out, 0), n)


def tangents(P):
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0)
    return unit(T)


def frames(P, N):
    """Frames along the centreline P (m,3) for the outward hint N ((3,) or (m,3)): T, B = T x N, N' = B x T."""
    P = np.asarray(P, float)
    T = tangents(P)
    N = np.broadcast_to(np.asarray(N, float), P.shape)
    N = N - (N * T).sum(1, keepdims=True) * T
    B = np.cross(T, N)
    bad = np.linalg.norm(B, axis=1) < 0.2 * np.maximum(np.linalg.norm(N, axis=1), 1e-9)
    if bad.any():
        good = np.flatnonzero(~bad)
        if not len(good):
            raise ValueError("frames: the outward hint is parallel to the centreline everywhere")
        for i in np.flatnonzero(bad):
            j = good[np.argmin(np.abs(good - i))]
            B[i] = B[j] - (B[j] @ T[i]) * T[i]
    # keep the sign continuous
    for i in range(1, len(B)):
        if B[i] @ B[i - 1] < 0:
            B[i] = -B[i]
    B = unit(B)
    Nn = unit(np.cross(B, T))
    return T, B, Nn


# ---------------------------------------------------------------- widths
ROUND_RINGS = 6                 # rings round a round tip's end (evenly by angle, so the end is a smooth half ellipse)


def taper_factor(sp, kind="point", start=0.55, power=1.5):
    """Width multiplier along s' in [0, 1]: 1 until `start`, then to 0 at the tip.
    point: (1 - t)^power (power > 1 concave needle tips, 1 straight); round: a half ellipse; blunt: constant."""
    sp = np.asarray(sp, float)
    t = np.clip((sp - start) / max(1.0 - start, 1e-6), 0.0, 1.0)
    if kind == "point":
        return (1.0 - t) ** power
    if kind == "round":
        return np.sqrt(np.clip(1.0 - t * t, 0.0, 1.0))
    if kind == "blunt":
        return np.ones_like(sp)
    raise ValueError(f"unknown tip kind {kind!r}")


def ring_places(rings, tip, tip_start):
    """s' (0 .. 1) of a sweep's rings: `rings` evenly spaced (pointed tips end in a tip vertex at 1, the others in a
    ring there); a round tip has ROUND_RINGS more, round its end at even angles from `tip_start` on, so a short round
    end is round however long the clump is."""
    if tip == "round":
        a = np.arange(ROUND_RINGS) / ROUND_RINGS * 0.5 * np.pi
        return np.concatenate([np.arange(rings) / rings * tip_start, tip_start + (1.0 - tip_start) * np.sin(a)])
    if tip == "point":
        return np.arange(rings) / rings
    return np.linspace(0.0, 1.0, rings)


@dataclass
class Piece:
    """What a sub-builder (braids, ears, tails ...) hands to hair.py: meshes and materials (bones, bodies and joints go
    straight into the shared `Rig`), plus `info` published in the part's info under its own key."""
    meshes: list = field(default_factory=list)
    materials: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)          # display frame name -> bone names


@dataclass
class Strip:
    """A swept clump. verts (n,3); faces (list of vertex index lists); per vertex: q across (-1 left edge .. +1 right
    edge, B direction), side (+1 outer arc, -1 inner arc, 0 edge or tip), arc (m from the root along the centreline),
    ctr (the ring centre), ring index (-1 for the tip vertex)."""
    verts: np.ndarray
    faces: list
    q: np.ndarray
    side: np.ndarray
    arc: np.ndarray
    ctr: np.ndarray
    ring: np.ndarray
    length: float
    R: int = 0                                  # vertices per ring
    rings: int = 0
    extra: dict = field(default_factory=dict)


def sweep(P, N, width, thick, *, tip="point", tip_start=0.55, tip_power=1.5, root_w=1.0, root_len=0.15, curv=0.0,
          rings=None, ring_step=0.018, k_outer=5, outer_frac=0.6, bulge=0.7, tilt=0.0, close_root=True,
          width_fn=None, thick_fn=None, end_taper=0.0, curv_fn=None, place=None, section="lens", solid=0.0):
    """Sweep a clump along the centreline P (m,3) with outward hint N.

    width, thick   full width / thickness (m) of the clump; width_fn(s') / thick_fn(s') -> multipliers (s' in 0..1)
    tip            "point" (concave needle), "round" (a half ellipse from tip_start on, with rings of its own round
                   it: ring_places) or "blunt" (flat cut, `tilt` slants it: fraction of the width)
    tip_start      where the taper starts (fraction of the length); tip_power the needle sharpness
    root_w         width multiplier at the very root, easing to 1 at root_len (fraction of the length)
    curv           lateral cupping (1/m): the edges bend towards the head; 0 = flat across; curv_fn(s') -> multiplier
    rings          number of rings (default: one per ring_step metres, at least 7; a round tip has ROUND_RINGS more)
    outer_frac     share of the thickness on the outer side of the centreline; bulge shapes the lens (< 1 = fuller)
    end_taper      blunt tips only: the width falls by this fraction over the last 15 % (rounded corners)
    place          place(points (R, 3) across a ring's middle surface, the ring's s', metres the section reaches under
                   its middle there) -> where they lie: a clump laid on a surface (the hair on a head) instead of
                   swept flat across; the thickness is added after
    section        "lens": the section's points evenly across it, its edges thin; "round": evenly round it by angle,
                   so its edges are round (with `bulge` 0.5 the section is an ellipse)
    solid          > 0: the clump is this share of its width thick wherever it is (into its point and its root with
                   its width), never more than `thick`; thick_fn still scales it"""
    P = np.asarray(P, float)
    L = float(arclen(P)[-1])
    if rings is None:
        rings = max(7, int(round(L / ring_step)))
    pointed = tip in ("point", "round")
    # ring parameters: pointed tips end with a tip vertex at s' = 1, blunt ones with a ring at s' = 1
    sp = ring_places(rings, tip, tip_start)
    n_r = len(sp)
    s_abs = sp * L
    sa = arclen(P)
    Pc = np.stack([np.interp(s_abs, sa, P[:, k]) for k in range(3)], -1)
    # frames from the dense polyline, then sampled at the rings (keeps tangents accurate)
    T, B, _ = frames(P, np.broadcast_to(np.asarray(N, float), P.shape))
    Tc = unit(np.stack([np.interp(s_abs, sa, T[:, k]) for k in range(3)], -1))
    Bc = unit(np.stack([np.interp(s_abs, sa, B[:, k]) for k in range(3)], -1))
    Nn = unit(np.cross(Bc, Tc))
    w = width * taper_factor(sp, tip, tip_start, tip_power)
    if width_fn is not None:
        w = w * width_fn(sp)
    if end_taper and tip == "blunt":
        w = w * (1.0 - end_taper * smoothstep((sp - 0.85) / 0.15))
    if root_w != 1.0:
        w = w * (root_w + (1.0 - root_w) * smoothstep(sp / max(root_len, 1e-6)))
    th = np.minimum(solid * w, thick) if solid > 0.0 else thick * taper_factor(sp, tip, tip_start, 1.0) ** 0.6
    if thick_fn is not None:
        th = th * thick_fn(sp)
    cv = curv * (np.ones(n_r) if curv_fn is None else curv_fn(sp))
    # cross-section
    m = k_outer
    qo = -np.cos(np.linspace(0.0, np.pi, m)) if section == "round" else np.linspace(-1.0, 1.0, m)
    qi = qo[1:-1][::-1]                                         # inner arc, right to left, interior only
    qs = np.concatenate([qo, qi])
    sd = np.concatenate([np.ones(m), -np.ones(len(qi))])
    sd[0] = sd[m - 1] = 0.0
    Rn = len(qs)
    lens = np.clip(1.0 - qs * qs, 0.0, 1.0) ** bulge
    verts = np.empty((n_r * Rn, 3))
    for i in range(n_r):
        x = qs * w[i] * 0.5
        mid = Pc[i] + np.outer(x, Bc[i]) - np.outer(0.5 * cv[i] * x * x, Nn[i])
        if place is not None:
            mid = place(mid, float(sp[i]), float(th[i]) * (1.0 - outer_frac))
        y = np.where(sd >= 0, th[i] * outer_frac, -th[i] * (1.0 - outer_frac)) * lens
        verts[i * Rn:(i + 1) * Rn] = mid + np.outer(y, Nn[i])
    if tip == "blunt" and tilt:
        i = n_r - 1
        verts[i * Rn:(i + 1) * Rn] -= np.outer(qs * w[i] * 0.5 * tilt, Tc[i])
    q_all = np.tile(qs, n_r)
    side_all = np.tile(sd, n_r)
    arc_all = np.repeat(s_abs, Rn)
    ctr_all = np.repeat(Pc, Rn, axis=0)
    ring_all = np.repeat(np.arange(n_r), Rn)
    faces = []
    for i in range(n_r - 1):
        for a in range(Rn):
            b = (a + 1) % Rn
            faces.append([i * Rn + a, i * Rn + b, (i + 1) * Rn + b, (i + 1) * Rn + a])
    if pointed:
        tip_pt = P[-1]
        verts = np.vstack([verts, tip_pt])
        q_all = np.append(q_all, 0.0)
        side_all = np.append(side_all, 0.0)
        arc_all = np.append(arc_all, L)
        ctr_all = np.vstack([ctr_all, tip_pt])
        ring_all = np.append(ring_all, -1)
        t_idx = len(verts) - 1
        base = (n_r - 1) * Rn
        for a in range(Rn):
            faces.append([base + a, base + (a + 1) % Rn, t_idx])
    else:
        base = (n_r - 1) * Rn
        faces.append(list(range(base, base + Rn)))
    if close_root:
        faces.append(list(range(Rn - 1, -1, -1)))
    return Strip(verts, faces, q_all, side_all, arc_all, ctr_all, ring_all, L, Rn, n_r)


def face_normals(verts, faces):
    """Unit normal of each face (Newell), (len(faces), 3)."""
    out = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        p = verts[list(f)]
        out[k] = np.cross(p[1] - p[0], p[2] - p[0]) if len(f) == 3 else np.sum(
            np.cross(p, np.roll(p, -1, axis=0)), axis=0)
    return unit(out)


def vertex_normals(verts, faces):
    """Area-weighted smooth vertex normals."""
    verts = np.asarray(verts, float)
    acc = np.zeros_like(verts)
    for f in faces:
        p = verts[list(f)]
        n = np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0) if len(f) > 3 else np.cross(p[1] - p[0], p[2] - p[0])
        for i in f:
            acc[i] += n
    return unit(acc)


def strip_normals(st, hint, mix=0.6, edge_mix=None):
    """Custom smooth normals for a `Strip`: the outer arc blends the geometric normal towards `hint` ((n,3) unit vectors,
    e.g. the normals of a smooth head-shaped proxy; mix = share of the hint) so a clump shades like part of one big form with
    a gradient along its length; the inner arc mirrors it; edge vertices keep the geometric normal unless `edge_mix` is given
    (then they blend towards the hint by that share, so a clump has no darker rim of its own); the tip vertex takes the mean
    normal of the last ring (a needle's own normal is ill-defined)."""
    geo = vertex_normals(st.verts, st.faces)
    hint = unit(hint)
    n = geo.copy()
    outer = st.side > 0
    inner = st.side < 0
    n[outer] = unit(mix * hint[outer] + (1 - mix) * geo[outer])
    n[inner] = unit(-mix * hint[inner] + (1 - mix) * geo[inner])
    if edge_mix is not None:
        edge = (st.side == 0) & (st.ring >= 0)
        n[edge] = unit(edge_mix * hint[edge] + (1 - edge_mix) * geo[edge])
    tip = st.ring < 0
    if tip.any():
        last = (st.ring == st.rings - 1) & outer
        n[tip] = unit(n[last].mean(0))[None, :]
    return n


def split_shell(st):
    """A `Strip` with its edge and tip vertices doubled, so the outer side and the inner side of the shell share no
    vertex and each carries normals of its own: a thin shell folds by nearly 180 degrees at its edges, and one normal
    there cannot face both ways (Blender keeps a custom normal within a quarter turn of the faces it shades). Returns
    (verts, faces, q, arc, side), side +1 on the outer side (edges and tip included), -1 on the inner."""
    shared = np.flatnonzero(st.side == 0)
    twin = np.full(len(st.verts), -1)
    twin[shared] = len(st.verts) + np.arange(len(shared))
    inner = st.side < 0
    faces = [[int(twin[i]) if twin[i] >= 0 else int(i) for i in f] if inner[list(f)].any() else list(f) for f in st.faces]
    side = np.concatenate([np.where(inner, -1.0, 1.0), -np.ones(len(shared))])
    return (np.vstack([st.verts, st.verts[shared]]), faces, np.concatenate([st.q, st.q[shared]]),
            np.concatenate([st.arc, st.arc[shared]]), side)


def shell_normals(verts, faces, side, hint, mix, outward=False):
    """Unit normals of a split shell (`split_shell`): each side's own geometric normals blended `mix` of the way (a
    number, or one per vertex) toward `hint` (n, 3) on the outer side and away from it on the inner. `outward`: the
    inner side takes the outer side's normals (its own turned round, blended toward `hint`), so the underside of a
    lock seen through a gap shades as its top does, never dark; one share per vertex (0 .. 1) blends the two."""
    geo = vertex_normals(verts, faces)
    m = np.asarray(mix, float)
    m = m[:, None] if m.ndim else m
    s = np.asarray(side, float)[:, None]
    w = np.asarray(outward, float)
    if w.ndim == 0:
        if outward:
            return unit(m * unit(hint) + (1.0 - m) * s * geo)
        return unit(m * s * unit(hint) + (1.0 - m) * geo)
    out = unit(m * unit(hint) + (1.0 - m) * s * geo)
    own = unit(m * s * unit(hint) + (1.0 - m) * geo)
    return unit(w[:, None] * out + (1.0 - w[:, None]) * own)


def solid_normals(st, hint, mix):
    """Unit normals of a solid clump (`sweep(section="round", solid=...)`: a closed section with round edges, one
    vertex at each edge): its own geometric normals blended toward `hint` (n, 3) over its outer side and away from it
    over its inner side, by `mix` (a number or one per vertex) times how far round the section the vertex is from its
    edges (all of it at the middle of each side, none at the edges). So a clump shades like the head across its face
    and by its own round form at its sides."""
    geo = vertex_normals(st.verts, st.faces)
    m = np.asarray(mix, float) * np.sqrt(np.clip(1.0 - st.q * st.q, 0.0, 1.0))
    sign = np.where(st.side < 0, -1.0, 1.0)
    return unit((m * sign)[:, None] * unit(hint) + (1.0 - m)[:, None] * geo)


# ---------------------------------------------------------------- accumulate into Mesh objects
class MeshAccum:
    """Collects blocks of vertices, faces, UVs, materials and bone weights into one `Mesh`."""

    def __init__(self, name, mats):
        self.name = name
        self.mats = list(mats)
        self._v, self._f, self._uv, self._fm, self._w, self._n = [], [], [], [], [], []
        self.count = 0

    def add(self, verts, faces, uv, mat=0, weights=None, normals=None):
        """Add a block. uv: per-vertex (n,2); mat: index into self.mats (or an int per face); weights: bone -> (n,)."""
        verts = np.asarray(verts, float)
        n = len(verts)
        off = self.count
        uv = np.asarray(uv, float)
        if uv.shape != (n, 2):
            raise ValueError(f"{self.name}: uv must be (n, 2) per vertex, got {uv.shape} for {n} vertices")
        self._v.append(verts)
        self._f.extend([[i + off for i in f] for f in faces])
        self._uv.append(uv)
        self._fm.extend([mat] * len(faces) if np.isscalar(mat) else list(mat))
        self._w.append((off, n, {b: np.asarray(w, float) for b, w in (weights or {}).items()}))
        self._n.append(None if normals is None else np.asarray(normals, float))
        self.count += n
        return off

    def to_mesh(self, smooth=True):
        verts = np.concatenate(self._v, 0) if self._v else np.zeros((0, 3))
        uv_v = np.concatenate(self._uv, 0) if self._uv else np.zeros((0, 2))
        corners = np.array([i for f in self._f for i in f], int)
        uv = uv_v[corners] if len(corners) else np.zeros((0, 2))
        weights = {}
        for off, n, ws in self._w:
            for b, w in ws.items():
                if b not in weights:
                    weights[b] = np.zeros(self.count)
                weights[b][off:off + n] = w
        normals = None
        if self._n and all(x is not None for x in self._n):
            normals = np.concatenate(self._n, 0)
        mats = [m for m in self.mats]
        return Mesh(name=self.name, verts=verts, faces=self._f, uv=uv, face_mat=np.asarray(self._fm, int),
                    mats=mats, weights=weights, normals=normals, smooth=smooth)
