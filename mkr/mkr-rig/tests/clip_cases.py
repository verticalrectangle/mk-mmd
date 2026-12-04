"""Cases for mkr-rig's `clip` module, written from the Python it ports (pure numpy, no Blender; seeded: it writes the
same cases again):

    cd <repo> && PYTHONPATH=. uv run python mkr/mkr-rig/tests/clip_cases.py [OUTDIR]
    ... clip_cases.py --bench DIR [--time]    the timing scenes (raw arrays, not kept in the repo), and the Python's times

Every public function of `mkmmd.core.clip` (and what the search uses of `mkmmd.core.fisheye`) on random input at every
scale: views and fisheye lenses of every fit, shift and field (180 and 360 degree fisheyes); triangles inside, outside,
grazing the view's sides (corners on a side, on an edge of the view, the camera at a corner), crossing the camera's
plane, enclosing the view, degenerate (collinear, a repeated corner, a point); boxes in front, behind, round the camera,
flat, negatively scaled; triangle soups and deforming grids in chunks; whole searches with solid boxes, meshes, ties and
empty views. Then the stage over the frames on a small animated scene (`walk.json`): what `Clip.frame` searches,
`Clip.key` keys and `Reach` keeps, computed by `Walk` below, a re-implementation of `mkmmd/blender/build/clip.py`'s
`Clip.frame`, `Clip.key` and `Reach` and of `mkmmd/blender/depth.py`'s `Depth` over arrays instead of Blender's scene
(those modules import bpy).

Arrays are base64 of little-endian values: {"shape", "f64" | "f32" | "i64"}.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py clip` after it.
"""
import base64
import json
import math
import os
import sys
import time

import numpy as np

from mkmmd.core import clip as CL
from mkmmd.core import fisheye as FE

HERE = os.path.dirname(os.path.abspath(__file__))
FITS = ("AUTO", "HORIZONTAL", "VERTICAL")


def arr(a, kind="f64"):
    dt = {"f64": "<f8", "f32": "<f4", "i64": "<i8", "i32": "<i4"}[kind]
    a = np.ascontiguousarray(a, dt)
    return {"shape": list(a.shape), kind: base64.b64encode(a.tobytes()).decode()}


def opt(x):
    """A number or None."""
    return None if x is None else arr([x])


def rot(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def affine(rng, scale=1.0, at=None, neg=True):
    """A random frame: a turn, a scale per axis (now and then negative or tiny), a translation."""
    s = 10 ** rng.uniform(-1, 1, 3)
    if neg:
        s *= rng.choice([-1, 1], 3)
    M = np.eye(4)
    M[:3, :3] = rot(rng) @ np.diag(s)
    M[:3, 3] = rng.normal(size=3) * scale if at is None else at
    return M


def view_args(rng):
    fit = FITS[rng.integers(3)]
    size = [int(rng.integers(64, 4096)), int(rng.integers(64, 4096))]
    shift = [float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4))] if rng.random() < 0.6 else [0.0, 0.0]
    return {"lens": float(rng.uniform(8, 300)), "sensor": float(rng.choice([24.0, 36.0, rng.uniform(5, 60)])),
            "size": size, "shift": shift, "fit": fit}


def make_view(v):
    return CL.View(v["lens"], v["sensor"], v["size"], v["shift"], v["fit"])


def vjson(v):
    """A view's arguments as the cases hold them (every number as its bits: a JSON reader may round)."""
    return {"fit": v["fit"], "num": arr([v["lens"], v["sensor"], *v["size"], *v["shift"]])}


FIELD_NUMS = ("fisheye_lens", "fisheye_fov", "sensor_width", "sensor_height", "shift_x", "shift_y") + \
    tuple(f"fisheye_polynomial_k{i}" for i in range(5)) + ("lens", "clip_end")


def fjson(cam):
    """A camera's fields as the cases hold them: the names, and the numbers of FIELD_NUMS in that order."""
    return {"type": cam["type"], "panorama_type": cam["panorama_type"], "sensor_fit": cam["sensor_fit"],
            "num": arr([cam.get(k, 0.0) for k in FIELD_NUMS])}


# ---------------------------------------------------------------------------------------------------------- the search
def views(rng):
    out = []
    for _ in range(60):
        v = view_args(rng)
        V = make_view(v)
        out.append({"view": vjson(v), "want": arr([V.xl, V.xr, V.yb, V.yt])})
    return out


def on_sides(rng, V, n, s):
    """Points exactly on the view's sides and edges (as Python floats put them there) at depth scale s."""
    P = []
    for _ in range(n):
        d = s * 10 ** rng.uniform(-1, 1)
        x, y = rng.uniform(V.xl, V.xr) * d, rng.uniform(V.yb, V.yt) * d
        k = rng.integers(7)
        if k == 0:
            x = V.xl * d
        elif k == 1:
            x = V.xr * d
        elif k == 2:
            y = V.yb * d
        elif k == 3:
            y = V.yt * d
        elif k == 4:
            x, y = V.xl * d, V.yt * d
        elif k == 5:
            x, y = V.xr * d, V.yb * d
        P.append([x, y, -d])
    return np.array(P)


def triangles(rng, V, n, s):
    """n triangles in the camera's axes at scale s, of every family."""
    fam = rng.integers(8, size=n)
    T = np.empty((n, 3, 3))
    for i, f in enumerate(fam):
        if f == 0:                                   # anywhere round the camera
            T[i] = rng.uniform(-1, 1, (3, 3)) * s
        elif f == 1:                                 # in front, partly in the view
            d = s * 10 ** rng.uniform(-1, 1, 3)
            T[i] = np.stack([rng.uniform(V.xl, V.xr, 3) * d * rng.uniform(0.5, 1.5, 3),
                             rng.uniform(V.yb, V.yt, 3) * d * rng.uniform(0.5, 1.5, 3), -d], 1)
        elif f == 2:                                 # corners on the sides and edges of the view
            T[i] = on_sides(rng, V, 3, s)
        elif f == 3:                                 # crossing the camera's plane
            T[i] = np.stack([rng.uniform(-1, 1, 3) * s, rng.uniform(-1, 1, 3) * s,
                             np.array([-1.0, 1.0, rng.uniform(-1, 1)]) * s * rng.uniform(0.01, 1, 3)], 1)
        elif f == 4:                                 # enclosing the view: only its edges pass through
            d = s * rng.uniform(0.5, 2)
            c = np.array([[-50.0, -50.0], [80.0, -40.0], [-30.0, 90.0]]) * s
            T[i] = np.stack([c[:, 0], c[:, 1], -d + rng.uniform(-0.3, 0.3, 3) * d], 1)
        elif f == 5:                                 # degenerate: collinear, a repeated corner, a point
            a, b = rng.uniform(-1, 1, 3) * s - [0, 0, s], rng.uniform(-1, 1, 3) * s - [0, 0, s]
            k = rng.integers(3)
            T[i] = [a, b, a + 0.37 * (b - a)] if k == 0 else [a, a, b] if k == 1 else [a, a, a]
        elif f == 6:                                 # one corner at the camera
            T[i] = rng.uniform(-1, 1, (3, 3)) * s
            T[i, 0] = 0.0
        else:                                        # thin slivers along a side
            p = on_sides(rng, V, 2, s)
            T[i] = [p[0], p[1], p[0] + rng.normal(size=3) * s * 1e-7]
    return T


def tri_depth_cases(rng):
    out = []
    for s in (1e-3, 0.05, 1.0, 30.0, 4e3):
        for _ in range(4):
            v = view_args(rng)
            V = make_view(v)
            T = triangles(rng, V, 130, s)
            out.append({"view": vjson(v), "tris": arr(T), "want": arr(CL.tri_depth(T, V))})
    return out


def box_inputs(rng, k, s):
    lo = rng.normal(size=(k, 3)) * s
    hi = lo + rng.uniform(0, 2, (k, 3)) * s * (rng.random((k, 3)) > 0.05)        # some flat
    M = np.stack([affine(rng, 3 * s) for _ in range(k)])
    inside = rng.random(k) < 0.15                                                 # the camera inside some boxes
    for i in np.flatnonzero(inside):
        p = lo[i] + rng.uniform(0, 1, 3) * (hi[i] - lo[i])
        M[i, :3, 3] = -M[i, :3, :3] @ p
    return lo, hi, M


def box_cases(rng):
    out = []
    for s in (1e-3, 0.3, 1.0, 50.0, 2e3):
        v = view_args(rng)
        V = make_view(v)
        lo, hi, M = box_inputs(rng, 60, s)
        out.append({"view": vjson(v), "lo": arr(lo), "hi": arr(hi), "m": arr(M),
                    "depth": arr(np.array([CL.box_depth(lo[i], hi[i], M[i], V)[0] for i in range(len(lo))])),
                    "bounds": arr(CL.corner_bounds(lo, hi, M, V))})
    return out


def chunk_cases(rng):
    out = []
    for n, size, q in ((0, 4, 0), (1, 4, 0), (5, 4, 0), (300, 16, 0), (1000, 256, 0), (700, 3, 1), (2000, 256, 1),
                       (513, 256, 0), (64, 1, 1)):
        c = rng.normal(size=(n, 3)) * rng.uniform(0.1, 10, 3)
        if q:
            c = np.round(c * 2) / 2                                               # ties
        got = CL.chunks(c, size)
        out.append({"centres": arr(c), "size": size, "want": [g.tolist() for g in got]})
    return out


def grid(rng, nx, ny, s):
    """A bumpy grid in its own frame: vertices (nx * ny, 3) and triangles."""
    x, y = np.meshgrid(np.linspace(-s, s, nx), np.linspace(-s, s, ny))
    z = rng.normal(size=x.shape) * s * 0.05
    V = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            F += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
    return V, np.array(F, np.int64).reshape(-1, 3)


def soup(rng, m, s):
    """A triangle soup: m triangles over a shared cloud of vertices."""
    V = rng.normal(size=(max(3, m // 2), 3)) * s
    F = rng.integers(0, len(V), (m, 3))
    return V, F


def mesh(rng, s):
    k = rng.integers(3)
    big = rng.random() < 0.25                                                     # most small, some of many chunks
    if k == 0:
        nx, ny = rng.integers(2, 26 if big else 8, 2)
        V, F = grid(rng, int(nx), int(ny), s)
    elif k == 1:
        V, F = soup(rng, int(rng.integers(1, 700 if big else 90)), s)
    else:
        V, F = np.zeros((0, 3)), np.zeros((0, 3), np.int64)                       # no triangles at all
        if rng.random() < 0.5:
            V, F = soup(rng, 3, s)
    return V.astype(np.float32).astype(float), F


def piece_cases(rng):
    out = []
    for _ in range(8):
        V, F = mesh(rng, rng.uniform(0.1, 10))
        V2 = V + rng.normal(size=V.shape) * 0.1
        p = CL.Piece(V, F)
        lo, hi = p.boxes(V2)
        out.append({"verts": arr(V), "tris": arr(F, "i64"), "verts2": arr(V2), "chunks": [c.tolist() for c in p.chunks],
                    "lo": arr(lo), "hi": arr(hi)})
    return out


def scene(rng, k, s, solid=0.3):
    """k objects: (lo, hi, M (object to camera), V or None, F)."""
    objs = []
    for _ in range(k):
        M = affine(rng, s)
        if rng.random() < 0.3:                                      # in front of the camera
            M[:3, 3] = [rng.normal() * s * 0.3, rng.normal() * s * 0.3, -abs(rng.normal()) * s]
        if rng.random() < solid:
            lo = rng.normal(size=3) * s * 0.1
            objs.append((lo, lo + rng.uniform(0, 1, 3) * s * 0.3, M, None, None))
        else:
            V, F = mesh(rng, s * 0.2)
            if len(V):
                lo, hi = V.min(0), V.max(0)
            else:
                lo = hi = np.zeros(3)
            objs.append((lo, hi, M, V, F))
    if k > 2 and rng.random() < 0.5:                                 # a twin: the same thing in the same place
        objs.append(objs[int(rng.integers(len(objs)))])
    return objs


def scene_json(objs):
    return [{"lo": arr(lo), "hi": arr(hi), "m": arr(M), **({} if V is None else {"verts": arr(V, "f32"), "tris": arr(F, "i32")})}
            for lo, hi, M, V, F in objs]


def gets(objs):
    out = []
    for lo, hi, M, V, F in objs:
        if V is None:
            out.append(lambda: None)
        else:
            p = CL.Piece(V, F)
            out.append(lambda p=p, V=V: (p, V))
    return out


def least_cases(rng, budget):
    out, size = [], 0
    specs = [(0, 1.0), (1, 1.0), (3, 0.01), (6, 1.0), (10, 5.0), (12, 0.5), (8, 100.0), (15, 2.0), (5, 1e-3), (20, 1.0)]
    for k, s in specs * 3:
        v = view_args(rng)
        objs = scene(rng, k, s)
        lo, hi, M, P = CL._arrays([((o[0], o[1]), o[2], g) for o, g in zip(objs, gets(objs))])
        d, at = CL.least_depth_of(lo, hi, M, P, make_view(v), who=True)
        c = {"view": vjson(v), "objects": scene_json(objs), "depth": arr([d]), "at": at}
        n = len(json.dumps(c))
        if size + n > budget:
            continue
        size += n
        out.append(c)
    return out


# ------------------------------------------------------------------------------------------------------------- fisheyes
def fields(rng, kind=None):
    kind = kind or ["FISHEYE_EQUISOLID", "FISHEYE_LENS_POLYNOMIAL", "MIRRORBALL", "bad"][rng.integers(4)]
    f = float(rng.uniform(4, 20))
    k = [0.0, -1.0 / f, 0.0, 0.0, 0.0]
    if kind == "bad":
        kind = "FISHEYE_LENS_POLYNOMIAL"
        k[int(rng.choice([0, 2, 3, 4]))] = 1e-3
        if rng.random() < 0.3:
            k[1] = 0.01
    fov = float(rng.choice([math.pi, 2 * math.pi, rng.uniform(0.5, 6.4), 3.6]))
    return {"type": "PANO", "panorama_type": kind, "fisheye_lens": f, "fisheye_fov": fov, "sensor_width": 36.0,
            "sensor_height": float(rng.choice([24.0, 0.0, 18.0])), "sensor_fit": FITS[rng.integers(3)],
            "shift_x": float(rng.choice([0.0, rng.uniform(-0.3, 0.3)])),
            "shift_y": float(rng.choice([0.0, rng.uniform(-0.3, 0.3)])),
            **{f"fisheye_polynomial_k{i}": k[i] for i in range(5)}}


def lens_reach(cam, size):
    try:
        return FE.from_blender(cam, size).reach()
    except FE.FisheyeError:
        return None


def lens_cases(rng):
    out = []
    for _ in range(80):
        cam = fields(rng)
        size = [int(rng.integers(64, 4096)), int(rng.integers(64, 4096))]
        out.append({"fields": fjson(cam), "size": size, "reach": opt(lens_reach(cam, size))})
    for fe in ({"fov": 180.0, "projection": "equisolid", "fill": "frame"},
               {"fov": 360.0, "projection": "equisolid", "fill": "circle"},
               {"fov": 360.0, "projection": "equidistant", "fill": "frame"},
               {"fov": 180.0, "projection": "equidistant", "fill": "circle"},
               {"fov": 230.0, "projection": "equisolid", "fill": "frame"}):
        for size in ([1920, 1080], [1080, 1920], [1024, 1024]):
            b = FE.blender(fe, size)
            cam = {"type": "PANO", "sensor_width": 36.0, "sensor_height": 24.0, "sensor_fit": "AUTO", "shift_x": 0.0,
                   "shift_y": 0.0, **{f"fisheye_polynomial_k{i}": 0.0 for i in range(5)}, **b}
            out.append({"fields": fjson(cam), "size": size, "reach": opt(lens_reach(cam, size))})
    return out


HALVES = (0.05, 0.6, math.pi / 2, 2.0, math.pi / 1.1, math.pi, 4.0)


def cone_cases(rng):
    out = []
    for half in HALVES:
        C = CL.Cone(half)
        for s in (1e-3, 1.0, 300.0):
            lo, hi, M = box_inputs(rng, 30, s)
            T = triangles(rng, CL.View(35, 36, [1920, 1080]), 60, s)
            out.append({"half": arr([half, C.half]), "lo": arr(lo), "hi": arr(hi), "m": arr(M),
                        "bounds": arr(CL.sphere_bounds(lo, hi, M, C)), "tris": arr(T),
                        "distance": arr(CL.tri_distance(T, C))})
    return out


def distance_cases(rng, budget):
    out, size = [], 0
    specs = [(0, 1.0), (1, 1.0), (4, 0.01), (8, 1.0), (12, 5.0), (6, 100.0), (15, 1.0), (10, 1e-3)]
    for k, s in specs * 4:
        half = float(rng.choice(HALVES))
        objs = scene(rng, k, s)
        lo, hi, M, P = CL._arrays([((o[0], o[1]), o[2], g) for o, g in zip(objs, gets(objs))])
        d, at = CL.least_distance_of(lo, hi, M, P, CL.Cone(half), who=True)
        c = {"half": arr([half]), "objects": scene_json(objs), "depth": arr([d]), "at": at}
        n = len(json.dumps(c))
        if size + n > budget:
            continue
        size += n
        out.append(c)
    return out


def near_cases():
    ds = [math.inf, -math.inf, math.nan, 0.0, -1.0, 1e-9, 0.001, 0.002, 0.0020000001, 0.5, 1.0, 37.25, 1e6]
    return {"depth": arr(ds), "near": arr([CL.near(d) for d in ds]),
            "clip_end": arr([100.0, 0.001, 5000.0]),
            "near_of": arr([[min(CL.near(d), 0.5 * e) for e in (100.0, 0.001, 5000.0)] for d in ds])}


# ------------------------------------------------------------------------------------------------------------ the walk
class Walk:
    """`Clip` (build/clip.py) with `Depth` (depth.py) over arrays: `scene` gives per frame the drawn things (name, lo,
    hi, world, mesh key or None), their vertices and triangles, the cameras."""

    def __init__(self, scene, table):
        self.scene = scene
        self.live = {}
        for e in table:
            a, b = e["keyed"]
            for cam, size in e["cameras"]:
                for f in range(int(a), int(b) + 1):
                    self.live.setdefault(f, []).append((cam, size))
        self.pieces = {}
        self.got, self.seen = {}, {}
        self.reach = Reach()

    # Depth.frame
    def depth_frame(self, f):
        boxes, mats, self.gets, self.read, self.names = [], [], [], {}, []
        for d in self.scene["frames"][f]["drawn"]:
            boxes.append((d["lo"], d["hi"]))
            mats.append(d["world"])
            self.gets.append(CL_none if d["mesh"] is None else (lambda d=d, f=f: self._piece(f, d)))
            self.names.append(d["name"])
        B = np.array(boxes, float).reshape(-1, 2, 3)
        self.lo, self.hi = B[:, 0], B[:, 1]
        self.M = np.array(mats, float).reshape(-1, 4, 4)

    def _piece(self, f, d):
        name = d["name"]
        if name in self.read:
            return self.read[name]
        V, F = self.scene["verts"][d["mesh"][0]], self.scene["tris"][d["mesh"][1]]
        n, m = len(V), len(F)
        kept = self.pieces.get(name)
        if kept is None or kept[1] != (n, m):
            kept = self.pieces[name] = (CL.Piece(V, F), (n, m))
        self.read[name] = got = (kept[0], V)
        return got

    def least(self, cam, size):
        self.who = None
        to_cam = np.linalg.inv(normalized(cam["world"]))
        M = to_cam @ self.M
        if cam["type"] == "PANO":
            try:
                lens = FE.from_blender(cam, size)
            except FE.FisheyeError:
                return None
            d, at = CL.least_distance_of(self.lo, self.hi, M, self.gets, CL.Cone(lens.reach()), who=True)
        elif cam["type"] != "PERSP":
            return None
        else:
            sensor = cam["sensor_height"] if cam["sensor_fit"] == "VERTICAL" else cam["sensor_width"]
            view = CL.View(cam["lens"], sensor, size, (cam["shift_x"], cam["shift_y"]), cam["sensor_fit"])
            d, at = CL.least_depth_of(self.lo, self.hi, M, self.gets, view, who=True)
        self.who = self.names[at] if at >= 0 else None
        return d

    # Clip.frame (a whole bake: no `kept`)
    def frame(self, f):
        cams = self.live.get(f)
        if not cams:
            return
        self.depth_frame(f)
        self.reach.add(f, self)
        for j, (cam, size) in enumerate(cams):
            c = self.scene["frames"][f]["cameras"][cam]
            d = self.least(c, size)
            self.seen[f"{f},{j}"] = [d, self.who]
            near = None if d is None else min(CL.near(d), 0.5 * c["clip_end"])
            if near is not None:
                self.got.setdefault(cam, []).append((f, near))

    def run(self):
        for f in sorted(self.live):
            self.frame(f)
        for rows in self.got.values():
            rows.sort(key=lambda r: r[0])


def CL_none():
    return None


def normalized(W):
    """Blender's Matrix.normalized() (each axis made unit), in 64 bits."""
    W = np.array(W, float).copy()
    for i in range(3):
        c = W[:3, i]
        d = c[0] * c[0] + c[1] * c[1] + c[2] * c[2]
        W[:3, i] = c * (1.0 / math.sqrt(d)) if d > 1e-35 else 0.0
    return W


class Reach:
    """build/clip.py's Reach (add, _close, save's arrays)."""

    def __init__(self):
        self.index, self.parts, self.blocks, self.last = {}, [], {}, None

    def add(self, f, depth):
        if not len(depth.lo):
            return
        b = int(f) // 16
        if b != self.last:
            self._close()
            self.last = b
        C = depth.lo[:, None, :] + CL.CORNERS[None] * (depth.hi - depth.lo)[:, None, :]
        W = np.einsum("kij,kcj->kci", depth.M[:, :3, :3], C) + depth.M[:, None, :3, 3]
        idx = np.array([self.index.setdefault(n, len(self.index)) for n in depth.names], np.int64)
        self.parts.append((idx, W.min(1), W.max(1)))

    def _close(self):
        if not self.parts:
            return
        parts = self.parts + ([self.blocks[self.last]] if self.last in self.blocks else [])
        u, inv = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
        L, H = np.full((len(u), 3), np.inf), np.full((len(u), 3), -np.inf)
        np.minimum.at(L, inv, np.concatenate([p[1] for p in parts]))
        np.maximum.at(H, inv, np.concatenate([p[2] for p in parts]))
        self.blocks[self.last], self.parts = (u, L, H), []

    def save(self):
        self._close()
        names = sorted(self.index, key=self.index.get)
        return {"names": names, "blocks": [{"block": b, "idx": self.blocks[b][0].tolist(), "lo": arr(self.blocks[b][1]),
                                            "hi": arr(self.blocks[b][2])} for b in sorted(self.blocks)]}


def world_of(rng, t, base, spin, path):
    """A thing's world matrix at time t: its base frame turned about z by spin * t and moved along path * t."""
    c, s = math.cos(spin * t), math.sin(spin * t)
    R = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    W = R @ base
    W[:3, 3] += np.asarray(path) * t
    return W


def look_at(eye, target, roll=0.0):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(r, f)
    c, s = math.cos(roll), math.sin(roll)
    r, u = c * r + s * u, -s * r + c * u
    W = np.eye(4)
    W[:3, 0], W[:3, 1], W[:3, 2], W[:3, 3] = r, u, -f, eye
    return W


def walk_case(rng):
    """A small animated scene over frames -4..44 (blocks -1, 0, 1, 2): a static ground grid, a deforming blob, a mesh
    whose triangle count changes on frame 25 and back on 38, a solid crate, instances scattered by one instancer (one
    name, many boxes), an object drawn only now and then, a box round one camera on some frames; cameras perspective
    (each fit, shifted, a short clip_end), fisheyes of 180 and 360 degrees, an orthographic one, a mirror ball, a lens
    polynomial mk does not project, and one with scale in its matrix."""
    names = ["ground", "blob", "morph", "crate", "scatter", "sometimes", "shell", "far"]
    N = {n: i for i, n in enumerate(names)}
    verts, tris = {}, {}
    gV, gF = grid(rng, 24, 24, 12.0)
    verts["ground"], tris["ground"] = gV.astype(np.float32).astype(float), gF
    bV, bF = grid(rng, 14, 14, 1.0)
    tris["blob"] = bF
    tris["morphA"], tris["morphB"] = soup(rng, 90, 0.6)[1] % 40, soup(rng, 140, 0.6)[1] % 40
    mV = rng.normal(size=(40, 3)) * 0.6
    verts["morph"] = mV.astype(np.float32).astype(float)
    sV, sF = soup(rng, 300, 0.5)
    verts["sometimes"], tris["sometimes"] = sV.astype(np.float32).astype(float), sF
    fV, fF = grid(rng, 5, 5, 3.0)
    verts["far"], tris["far"] = fV.astype(np.float32).astype(float), fF
    ground_w = np.eye(4)
    blob_base, morph_base, crate_base = affine(rng, 0, at=[1.0, 2.0, 1.0]), affine(rng, 0, at=[-2.0, 1.0, 0.8]), \
        affine(rng, 0, at=[3.0, -2.0, 0.5], neg=False)
    scatter = [affine(rng, 0, at=[rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(0, 2)]) for _ in range(5)]
    far_w = affine(rng, 0, at=[0.0, 400.0, 30.0])
    table = [{"keyed": [-4, 20], "cameras": [["camA", [1920, 1080]], ["fish", [1080, 1080]]]},
             {"keyed": [14.0, 44.0], "cameras": [["camB", [1080, 1920]], ["fish360", [1920, 1080]],
                                                 ["ortho", [1920, 1080]]]},
             {"keyed": [30, 40], "cameras": [["mirror", [512, 512]], ["badpoly", [800, 600]], ["shallow", [640, 480]],
                                             ["scaled", [1920, 1080]]]},
             {"keyed": [41.7, 44], "cameras": [["camA", [1280, 720]]]}]
    frames = {}
    for f in range(-4, 45):
        t = f / 24.0
        drawn = [{"name": N["ground"], "lo": gV.min(0), "hi": gV.max(0), "world": ground_w, "mesh": ["ground", "ground"]}]
        V = bV.copy()
        V[:, 2] += 0.3 * np.sin(3 * bV[:, 0] + f * 0.4) * np.cos(2 * bV[:, 1] - f * 0.3)
        V = V.astype(np.float32).astype(float)
        verts[f"blob{f}"] = V
        drawn.append({"name": N["blob"], "lo": V.min(0), "hi": V.max(0), "world": world_of(rng, t, blob_base, 0.7, [0.2, 0, 0]),
                      "mesh": [f"blob{f}", "blob"]})
        mt = "morphB" if 25 <= f < 38 else "morphA"
        drawn.append({"name": N["morph"], "lo": mV.min(0), "hi": mV.max(0), "world": world_of(rng, t, morph_base, -1.1, [0, 0.1, 0]),
                      "mesh": ["morph", mt]})
        drawn.append({"name": N["crate"], "lo": np.array([-0.5, -0.5, 0.0]), "hi": np.array([0.5, 0.5, 1.0]),
                      "world": world_of(rng, t, crate_base, 0.0, [0, 0, 0.05]), "mesh": None})
        for k, S in enumerate(scatter):
            drawn.append({"name": N["scatter"], "lo": np.array([-0.2, -0.2, -0.2]), "hi": np.array([0.2, 0.2, 0.6]),
                          "world": world_of(rng, t, S, 0.2 * k, [0, 0, 0]), "mesh": None})
        if f % 5 in (1, 2):
            drawn.append({"name": N["sometimes"], "lo": sV.min(0), "hi": sV.max(0),
                          "world": affine(np.random.default_rng(f + 100), 0, at=[0.0, 3.0 + 0.1 * f, 1.5]),
                          "mesh": ["sometimes", "sometimes"]})
        cam_a = look_at(np.array([6 * math.cos(t), -6 * math.sin(t) - 3, 1.6]), [0.0, 0.0, 0.8], 0.1 * t)
        if 8 <= f <= 12:                                       # camera A inside the shell on these frames
            shell = np.eye(4)
            shell[:3, 3] = cam_a[:3, 3] - [0.1, 0.0, 0.0]
            drawn.append({"name": N["shell"], "lo": np.array([-0.5, -0.5, -0.5]), "hi": np.array([0.5, 0.5, 0.5]),
                          "world": shell, "mesh": None})
        drawn.append({"name": N["far"], "lo": fV.min(0), "hi": fV.max(0), "world": far_w, "mesh": ["far", "far"]})
        persp = {"type": "PERSP", "panorama_type": "FISHEYE_EQUISOLID", "fisheye_lens": 10.5, "fisheye_fov": math.pi,
                 "sensor_width": 36.0, "sensor_height": 24.0, "sensor_fit": "AUTO", "shift_x": 0.0, "shift_y": 0.0,
                 "clip_end": 5000.0, **{f"fisheye_polynomial_k{i}": 0.0 for i in range(5)}}
        sc = np.diag([1.3, 0.7, 2.0, 1.0])
        cams = {
            "camA": {**persp, "world": cam_a, "lens": 35.0 + f * 0.5},
            "camB": {**persp, "world": look_at(np.array([0.5, 4.0 + 0.05 * f, 0.7]), [1.0, 2.0, 1.0]), "lens": 50.0,
                     "sensor_fit": "VERTICAL", "shift_x": 0.1, "shift_y": -0.05},
            "fish": {**persp, "type": "PANO", **FE.blender({"fov": 180.0, "projection": "equisolid", "fill": "frame"},
                                                            [1080, 1080]),
                     "world": look_at(np.array([1.0, 0.0, 1.5]), [1.0, 2.0, 1.2]), "lens": 50.0},
            "fish360": {**persp, "type": "PANO", **FE.blender({"fov": 360.0, "projection": "equidistant", "fill": "circle"},
                                                               [1920, 1080]),
                        "world": look_at(np.array([-1.0, 1.0, 1.0 + 0.02 * f]), [0.0, 0.0, 1.0]), "lens": 50.0},
            "ortho": {**persp, "type": "ORTHO", "world": cam_a, "lens": 50.0},
            "mirror": {**persp, "type": "PANO", "panorama_type": "MIRRORBALL", "world": cam_a, "lens": 50.0},
            "badpoly": {**persp, "type": "PANO", "panorama_type": "FISHEYE_LENS_POLYNOMIAL", "fisheye_polynomial_k1": -0.1,
                        "fisheye_polynomial_k2": 0.01, "world": cam_a, "lens": 50.0},
            "shallow": {**persp, "world": look_at(np.array([0.0, -9.0, 3.0]), [0.0, 0.0, 0.0]), "lens": 24.0,
                        "sensor_fit": "HORIZONTAL", "clip_end": 0.8 + 0.1 * (f % 3)},
            "scaled": {**persp, "world": look_at(np.array([2.0, -5.0, 2.0]), [0.0, 0.0, 1.0]) @ sc, "lens": 85.0},
        }
        frames[f] = {"drawn": drawn, "cameras": cams}
    sc = {"frames": frames, "verts": verts, "tris": tris}
    # the table as Clip.__init__ reads it ((camera, size) per output)
    table = [{"keyed": e["keyed"], "cameras": [tuple(c) for c in e["cameras"]]} for e in table]
    w = Walk(sc, table)
    w.run()
    bake_frames = list(range(-6, 47))
    clip_at = {}
    for cam, rows in w.got.items():
        kf = [r[0] for r in rows]
        kv = np.array([r[1] for r in rows], np.float32)
        out = []
        for f in bake_frames:                                 # FCurve.evaluate of CONSTANT keys
            i = max(0, int(np.searchsorted(kf, f, side="right")) - 1)
            out.append(float(kv[i]))
        clip_at[cam] = out
    walk = {
        "names": names,
        "frames": {str(f): {"drawn": [{"name": d["name"], "box": arr(np.concatenate([d["lo"], d["hi"], np.ravel(d["world"])])),
                                       "mesh": d["mesh"]} for d in fr["drawn"]],
                            "cameras": {k: {**fjson(c), "world": arr(c["world"])} for k, c in fr["cameras"].items()
                                        if any(k == cam for cam, _ in w.live.get(f, ()))}}
                   for f, fr in frames.items()},
        "table": [{"keyed": e["keyed"], "cameras": [[c, list(s)] for c, s in e["cameras"]]} for e in table],
        "seen": {k: [opt(v[0]), v[1]] for k, v in w.seen.items()},
        "keys": [[cam, arr([f for f, _ in rows], "i64"), arr([v for _, v in rows])] for cam, rows in w.got.items()],
        "reach": w.reach.save(),
        "bake_frames": bake_frames,
        "clip_at": {k: arr(v, "f32") for k, v in clip_at.items()},
    }
    meshes = {"verts": {k: arr(np.asarray(v, np.float32), "f32") for k, v in verts.items()},
              "tris": {k: arr(v, "i64") for k, v in tris.items()}}
    return walk, meshes


# -------------------------------------------------------------------------------------------------------------- bench
def bench_scene(rng, objects=600, total=2_000_000):
    """The timing scene: `objects` meshes (grids and soups) of `total` triangles in all round a camera at the origin
    looking down -y, some near it, most farther, every one with its own frame."""
    per = total // objects
    V, F, lo, hi, W = [], [], [], [], []
    for i in range(objects):
        n = max(2, math.ceil(math.sqrt(per / 2)) + 1)
        v, f = grid(rng, n, n, rng.uniform(0.2, 1.5)) if i % 3 else soup(rng, per, rng.uniform(0.1, 0.6))
        f = f[:per]
        v = v.astype(np.float32).astype(float)
        V.append(v)
        F.append(f)
        lo.append(v.min(0))
        hi.append(v.max(0))
        r = 10 ** rng.uniform(0.5, 2.0)
        a = rng.uniform(0, 2 * math.pi)
        M = np.eye(4)
        M[:3, :3] = rot(rng) * rng.uniform(0.5, 2.0)
        M[:3, 3] = [r * math.cos(a), r * math.sin(a), rng.uniform(-1, 4)]
        W.append(M)
    return V, F, np.array(lo), np.array(hi), np.array(W)


def bench(out, timing):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(13)
    V, F, lo, hi, W = bench_scene(rng)
    nv = np.array([len(v) for v in V], np.int64)
    nf = np.array([len(f) for f in F], np.int64)
    np.concatenate(V).astype("<f8").tofile(f"{out}/verts.f64")
    np.concatenate(F).astype("<i8").tofile(f"{out}/tris.i64")
    nv.tofile(f"{out}/nverts.i64")
    nf.tofile(f"{out}/ntris.i64")
    lo.astype("<f8").tofile(f"{out}/lo.f64")
    hi.astype("<f8").tofile(f"{out}/hi.f64")
    W.astype("<f8").tofile(f"{out}/world.f64")
    cams = [look_at(np.array([0.0, 0.0, 1.6]), [0.0, -10.0, 1.2]), look_at(np.array([5.0, 5.0, 1.0]), [40.0, 20.0, 2.0]),
            look_at(np.array([0.0, 0.0, 30.0]), [0.0, 1.0, 0.0])]
    np.array(cams).astype("<f8").tofile(f"{out}/cams.f64")
    walk_cams = np.array([[look_at(np.array([0.002 * f, 0.0, 1.6]), [0.002 * f, -10.0, 1.2]),
                           look_at(np.array([5.0, 5.0 + 0.001 * f, 1.0]), [40.0, 20.0, 2.0]),
                           look_at(np.array([0.0, 0.0, 30.0 - 0.005 * f]), [0.0, 1.0, 0.0])]
                          for f in range(BENCH_FRAMES)])
    walk_cams.astype("<f8").tofile(f"{out}/walk_cams.f64")
    view = {"lens": 35.0, "sensor": 36.0, "size": [1920, 1080], "shift": [0.0, 0.0], "fit": "AUTO"}
    res = {"view": view, "objects": int(len(V)), "triangles": int(nf.sum()), "cameras": []}
    if timing:
        t0 = time.perf_counter()
        pieces = [CL.Piece(v, f) for v, f in zip(V, F)]
        res["piece_seconds"] = time.perf_counter() - t0
        gets = [lambda p=p, v=v: (p, v) for p, v in zip(pieces, V)]
        for c in cams:
            M = np.linalg.inv(c) @ W
            for p in pieces:
                p._for = None                                    # the chunks' boxes made again, as on a new frame
            t0 = time.perf_counter()
            d, at = CL.least_depth_of(lo, hi, M, gets, make_view(view), who=True)
            t1 = time.perf_counter()
            for p in pieces:
                p._for = None
            t2 = time.perf_counter()
            dd, aa = CL.least_distance_of(lo, hi, M, gets, CL.Cone(math.pi / 2), who=True)
            t3 = time.perf_counter()
            res["cameras"].append({"depth": d, "at": at, "seconds": t1 - t0, "distance": dd, "dat": aa,
                                   "distance_seconds": t3 - t2})
        # the stage over the first frames of the walk (the Rust walks all BENCH_FRAMES)
        frames = {}
        persp = {"type": "PERSP", "panorama_type": "FISHEYE_EQUISOLID", "lens": 35.0, "sensor_width": 36.0,
                 "sensor_height": 24.0, "sensor_fit": "AUTO", "shift_x": 0.0, "shift_y": 0.0, "clip_end": 5000.0,
                 "fisheye_lens": 10.5, "fisheye_fov": math.pi, **{f"fisheye_polynomial_k{i}": 0.0 for i in range(5)}}
        fish = {**persp, "type": "PANO", **FE.blender({"fov": 180.0, "projection": "equisolid", "fill": "frame"},
                                                      [1080, 1920])}
        for f in range(WALK_PY):
            drawn = [{"name": i, "lo": lo[i], "hi": hi[i], "world": bench_world(W[i], i, f), "mesh": [i, i]}
                     for i in range(len(V))]
            frames[f] = {"drawn": drawn, "cameras": {"a": {**persp, "world": walk_cams[f, 0]},
                                                     "b": {**persp, "world": walk_cams[f, 1]},
                                                     "c": {**fish, "world": walk_cams[f, 2]}}}
        w = Walk({"frames": frames, "verts": dict(enumerate(V)), "tris": dict(enumerate(F))},
                 [{"keyed": [0, WALK_PY - 1], "cameras": [("a", [1080, 1920]), ("b", [1080, 1920]), ("c", [1080, 1920])]}])
        t0 = time.perf_counter()
        w.run()
        res["walk_frames"] = WALK_PY
        res["walk_seconds"] = time.perf_counter() - t0
        res["walk_seen"] = {k: [v[0], v[1]] for k, v in w.seen.items()}
    with open(f"{out}/bench.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "walk_seen"}, indent=1))


BENCH_FRAMES = 2741          # the bench's frames
WALK_PY = 24                 # frames the Python walks for its time


def bench_world(W, i, f):
    """Thing i's world matrix on frame f of the timing walk: its own, moved a little each frame."""
    W = W.copy()
    W[:3, 3] += [0.003 * f * math.sin(i), 0.003 * f * math.cos(i), 0.0]
    return W


def main():
    if "--bench" in sys.argv:
        bench(sys.argv[sys.argv.index("--bench") + 1], "--time" in sys.argv)
        return
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "clip")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(2026)
    walk, meshes = walk_case(np.random.default_rng(7))
    files = {
        "basics": {"views": views(rng), "near": near_cases(), "lenses": lens_cases(rng), "chunks": chunk_cases(rng)},
        "tri_depth": {"tri_depth": tri_depth_cases(rng)},
        "boxes": {"boxes": box_cases(rng), "pieces": piece_cases(rng)},
        "cones": {"cones": cone_cases(rng)},
        "least_a": {"least": least_cases(rng, 280_000)},
        "least_b": {"least": least_cases(rng, 280_000)},
        "distance_a": {"distance": distance_cases(rng, 280_000)},
        "distance_b": {"distance": distance_cases(rng, 280_000)},
        "walk": {"walk": walk},
        "walk_meshes": {"walk_meshes": meshes},
    }
    for name, body in files.items():
        p = os.path.join(out, f"{name}.json")
        with open(p, "w") as fh:
            json.dump(body, fh, separators=(",", ":"), default=_plain)
        print(f"{p}: {os.path.getsize(p) // 1024} KB")


def _plain(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
