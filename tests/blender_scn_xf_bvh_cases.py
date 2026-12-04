"""Records how mathutils' BVHTree and KDTree answer (Blender 4.2.3), for tests/test_scn_xf_bvh.py (seeded):

    bl -b --factory-startup --python tests/blender_scn_xf_bvh_cases.py -- tests/data

writes `scn_xf_bvh_ray.json`, `scn_xf_bvh_near.json` (per mesh: vertices, polygons, all_triangles, and per query
the answer `[location, normal, index, distance]` or null) and `scn_xf_bvh_kd.json` (per tree: points, indices, and
per query `find`, `find_n`, `find_range`). The meshes: single random triangles (the arithmetic), grids of quads and
of triangles with rays and points aimed at their vertices, edges and centres (the ties), a grid turned in space, a
doubled grid (equal faces), an ellipsoid of quads and triangle fans (rays from inside), lattice triangle soups
(shared coordinates: equal keys in the tree), a non-planar n-gon fan; limits exactly at the hit, rays starting on
the surface."""
import json
import math
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "tests/data"


def res(r):
    return None if r[0] is None else [list(r[0]), list(r[1]), r[2], r[3]]


def grid(nx, ny, quads=True):
    xs, ys = np.meshgrid(np.arange(nx + 1, dtype=float), np.arange(ny + 1, dtype=float), indexing="xy")
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    P = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            P += [[a, b, c, d]] if quads else [[a, b, c], [a, c, d]]
    return V, P


def sphere(nu, nv):
    V = [(0, 0, 1.0)]
    for j in range(1, nv):
        th = math.pi * j / nv
        V += [(math.sin(th) * math.cos(2 * math.pi * i / nu), math.sin(th) * math.sin(2 * math.pi * i / nu),
               math.cos(th)) for i in range(nu)]
    V.append((0, 0, -1.0))
    P = [[0, 1 + i, 1 + (i + 1) % nu] for i in range(nu)]
    for j in range(nv - 2):
        for i in range(nu):
            a, b = 1 + j * nu + i, 1 + j * nu + (i + 1) % nu
            P.append([a, a + nu, b + nu, b])
    a = 1 + (nv - 2) * nu
    P += [[a + (i + 1) % nu, a + i, len(V) - 1] for i in range(nu)]
    return np.array(V), P


def meshes(rng):
    out = []
    for k in range(15):
        V = np.float32(rng.normal(size=(3, 3)) * rng.choice([0.1, 1.0, 10.0])).astype(float)
        out.append(("tri%d" % k, V, [[0, 1, 2]], False, 5))
    for nx, ny in ((2, 1), (3, 3)):
        out.append(("grid_q%dx%d" % (nx, ny), *grid(nx, ny, True), False, 0))
        out.append(("grid_t%dx%d" % (nx, ny), *grid(nx, ny, False), True, 0))
    V, P = grid(4, 3, True)
    M = np.array([[0.8, -0.6, 0.0], [0.48, 0.64, 0.6], [-0.36, -0.48, 0.8]])
    out.append(("grid_rot", np.float32(V * 0.37 @ M.T + (0.3, -1.2, 2.5)).astype(float), P, False, 0))
    V, P = grid(3, 3, True)
    out.append(("grid_dup", V, P + P[::-1], False, 0))
    V, P = sphere(6, 4)
    out.append(("ellipsoid", np.float32(V * (0.6, 0.4, 0.9)).astype(float), P, False, 0))
    for k in range(2):
        n = 16
        C = rng.integers(-2, 3, size=(n, 3)).astype(float)
        V = np.repeat(C, 3, 0)
        V[1::3] += rng.integers(0, 2, size=(n, 3)) + (0.5, 0, 0)
        V[2::3] += rng.integers(-1, 1, size=(n, 3)) + (0, 0.5, 0)
        out.append(("lattice%d" % k, V, [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(n)], False, 0))
    ang = np.linspace(0, 2 * math.pi, 7)[:-1]
    V = np.stack([np.cos(ang), np.sin(ang), 0.2 * np.cos(3 * ang)], 1)
    out.append(("hexagon", np.float32(V).astype(float), [list(range(6))], False, 0))
    return out


def record_bvh(rng):
    rays_all, near_all = [], []
    for name, V, P, all_tri, nrand in meshes(rng):
        t = BVHTree.FromPolygons(V.tolist(), P, all_triangles=all_tri)
        lo, hi = V.min(0), V.max(0)
        span = float((hi - lo).max())
        rays, near, rngq = [], [], []
        if nrand:   # one triangle: rays and points anywhere around it
            for _ in range(nrand):
                w = rng.dirichlet((1, 1, 1))
                tg = w @ V
                o = np.float32(tg + rng.normal(size=3) * span).astype(float)
                d = np.float32((tg - o) * rng.uniform(0.3, 3.0)).astype(float)
                rays.append([o.tolist(), d.tolist(), None, res(t.ray_cast(Vector(o), Vector(d)))])
                p = np.float32(V.mean(0) + rng.normal(size=3) * span).astype(float)
                near.append([p.tolist(), None, res(t.find_nearest(Vector(p)))])
        else:
            tg = [V[i] for i in range(len(V))]
            for p in P:
                tg += [(V[a] + V[b]) / 2 for a, b in zip(p, p[1:] + p[:1])] + [V[p].mean(0)]
            dirs = [(0, 0, -1), (0, 0, 1), (0.3, 0.2, -1), (1, 1, -1), (-1, 0, 0)]
            for g in tg:
                for d in dirs[:2] if len(tg) > 20 else dirs[:3]:
                    d = np.array(d, float)
                    o = g - d * (span * 0.7)
                    rays.append([o.tolist(), d.tolist(), None, res(t.ray_cast(Vector(o), Vector(d)))])
                for s in (0.3,):
                    off = rng.normal(size=3)
                    p = g + off * (s * span * 0.2 / max(np.linalg.norm(off), 1e-9))
                    near.append([p.tolist(), None, res(t.find_nearest(Vector(p)))])
                p = g + (0, 0, 0.5)
                near.append([p.tolist(), None, res(t.find_nearest(Vector(p)))])
            for k in range(9):
                o = lo + (hi - lo) * rng.uniform(-0.2, 1.2, 3)
                d = rng.normal(size=3)
                lim = None if k % 3 else float(rng.uniform(0.0, span))
                r = t.ray_cast(Vector(o), Vector(d)) if lim is None else t.ray_cast(Vector(o), Vector(d), lim)
                rays.append([o.tolist(), d.tolist(), lim, res(r)])
                p = lo + (hi - lo) * rng.uniform(-0.3, 1.3, 3)
                r = t.find_nearest(Vector(p)) if lim is None else t.find_nearest(Vector(p), lim)
                near.append([p.tolist(), lim, res(r)])
                if k % 5 == 0:
                    rad = float(rng.uniform(0, span * 0.5))
                    rngq.append([p.tolist(), rad, [res(x) for x in t.find_nearest_range(Vector(p), rad)]])
            for k in range(6):
                g = tg[rng.integers(len(tg))]
                d = np.array(dirs[k % len(dirs)], float)
                o = g - d * 0.5
                r = t.ray_cast(Vector(o), Vector(d))
                if r[0] is not None:
                    for lim in (r[3], float(np.nextafter(np.float32(r[3]), np.float32(np.inf)))):
                        rays.append([o.tolist(), d.tolist(), lim, res(t.ray_cast(Vector(o), Vector(d), lim))])
                p = g + rng.normal(size=3) * 0.3
                r = t.find_nearest(Vector(p))
                if r[0] is not None:
                    for lim in (r[3], float(np.nextafter(np.float32(r[3]), np.float32(np.inf)))):
                        near.append([p.tolist(), lim, res(t.find_nearest(Vector(p), lim))])
        mesh = {"name": name, "vertices": V.tolist(), "polygons": P, "all_triangles": all_tri}
        rays_all.append({**mesh, "rays": rays})
        near_all.append({**mesh, "nearest": near, "range": rngq})
    return rays_all, near_all


def record_kd(rng):
    out = []
    for k in range(9):
        n = int(rng.choice([1, 2, 5, 13, 30, 60]))
        kind = k % 3
        if kind == 0:
            P = rng.normal(size=(n, 3))
        elif kind == 1:
            P = rng.integers(-2, 3, size=(n, 3)).astype(float)
        else:
            P = rng.integers(-3, 4, size=(n, 3)).astype(float) * 0.1 + 0.05
        P = np.float32(P).astype(float)
        idx = rng.permutation(n) if k % 2 else np.arange(n)
        t = KDTree(n)
        for i in range(n):
            t.insert(P[i], int(idx[i]))
        t.balance()
        qs = []
        for j in range(14):
            q = P[rng.integers(n)] + (rng.integers(-1, 2, 3) * 0.5 if kind else rng.normal(size=3) * 0.1) \
                if j % 2 else rng.uniform(-3, 3, 3)
            q = [float(x) for x in np.float32(q)]
            cv = lambda r: None if r[0] is None else [list(r[0]), r[1], r[2]]   # noqa: E731
            nn, rad = int(rng.integers(0, 6)), float(rng.uniform(0, 1.5))
            qs.append([q, cv(t.find(Vector(q))), nn, [cv(x) for x in t.find_n(Vector(q), nn)], rad,
                       [cv(x) for x in t.find_range(Vector(q), rad)]])
        out.append({"points": P.tolist(), "indices": idx.tolist(), "queries": qs})
    return out


def main():
    rng = np.random.default_rng(20261204)
    rays, near = record_bvh(rng)
    kd = record_kd(rng)
    for name, data in (("ray", rays), ("near", near), ("kd", kd)):
        with open(os.path.join(OUT, f"scn_xf_bvh_{name}.json"), "w") as fh:
            json.dump(data, fh, separators=(",", ":"))
        assert os.path.getsize(fh.name) < 300_000, (name, os.path.getsize(fh.name))


main()
