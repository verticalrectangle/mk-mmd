"""`mathutils.bvhtree.BVHTree` and `mathutils.kdtree.KDTree` outside Blender, on `mkr-rig`'s `xfbvh` trees: the same
tree as Blender's, the same 32-bit arithmetic, so the same answers bit for bit (hit, polygon index on ties,
location, normal, distance; the KD tree's nearest and n nearest); see `mkr/mkr-rig/src/xfbvh.rs` for the rules
learned from Blender's numbers (`tests/data/scn_xf_bvh*.json`, `tests/test_scn_xf_bvh.py`).

Also the ARRAY forms, on either backend (Blender's trees answer them by a loop over mathutils' own queries):
`ray_cast_many(tree, origins, directions, distance=None)`, `find_nearest_many(tree, points, distance=None)` ->
`{"hit" [N] bool, "location" [N, 3], "normal" [N, 3], "index" [N] int64 (-1: none), "distance" [N]}` (float64
holding mathutils' float32 values; NaN where there is no hit); `find_n_many(kdtree, points, n)` -> `{"co" [N, n, 3],
"index" [N, n] (-1 past the found), "distance" [N, n]}`.

Not matched (documented by the cases): `ray_cast` exactly through a vertex whose box plane rounds onto the ray (an
axis-parallel ray at a coordinate of 2 and more: Blender's 0 · ∞ slab rule is only partly known), `find_range`'s
order among EQUAL distances, `KDTree.find(filter=)`'s choice among equal distances, `BVHTree.overlap`,
`FromBMesh`/`FromObject` (no stage calls them natively), `ray_cast` with `epsilon` > 0 (Blender's sphere cast).
This module imports nothing from Blender and loads the library only when a tree is built."""
import ctypes as C

import numpy as np

FLT_MAX = 3.4028234663852886e38
_P, _SZ, _D = C.c_void_p, C.c_size_t, C.c_double
_SIGS = {
    "mkr_rig_xbvh_new": [_P, _SZ, _P, _SZ, _P, _SZ, _D, _P],
    "mkr_rig_xbvh_free": [_P],
    "mkr_rig_xbvh_query": [_P, _P, _P, _P, _SZ, _SZ, _P, _P, _P, _P],
    "mkr_rig_xbvh_range": [_P, _P, _D, _SZ, _P, _P, _P, _P, _P],
    "mkr_rig_xkd_new": [_P, _SZ, _P],
    "mkr_rig_xkd_free": [_P],
    "mkr_rig_xkd_find_n": [_P, _P, _SZ, _SZ, _P, _P],
    "mkr_rig_xkd_range": [_P, _P, _D, _SZ, _P, _P, _P],
}
_fns = {}


def _fn(name):
    f = _fns.get(name)
    if f is None:
        from mkmmd.native import rig
        f = _fns[name] = rig.lib().bind(name, _SIGS[name], restype=None if name.endswith("_free") else C.c_int32)
    return f


def _call(name, *args):
    from mkmmd.native import rig
    rig._check(_fn(name)(*args))


def _vec(a):
    from mkmmd.scn._xf import Vector
    return Vector._n(np.array(a, np.float64))


def _v3(x, what):
    a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, np.float64).reshape(-1)
    if a.shape != (3,):
        raise ValueError(f"{what}: sequence size is {a.size}, expected 3")
    return a


def _dist(d):
    return FLT_MAX if d is None else float(d)


def _rows3(a, what):
    a = np.ascontiguousarray(np.asarray(a, np.float64))
    if a.ndim == 1 and a.size == 3:
        a = a.reshape(1, 3)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{what}: shape {a.shape}, not [N, 3]")
    return a


# BVHTree ------------------------------------------------------------------------------------------------------------

class BVHTree:
    """`mathutils.bvhtree.BVHTree` (built by `FromPolygons`)."""
    __slots__ = ("_h", "_eps")

    def __init__(self):
        raise TypeError("BVHTree: build one with BVHTree.FromPolygons(vertices, polygons)")

    @classmethod
    def FromPolygons(cls, vertices, polygons, all_triangles=False, epsilon=0.0):
        V = vertices if isinstance(vertices, np.ndarray) else np.array([tuple(v) for v in vertices], np.float64)
        V = np.ascontiguousarray(V, np.float64).reshape(-1, 3)
        offsets = None
        if isinstance(polygons, np.ndarray) and polygons.ndim == 2:
            P = np.ascontiguousarray(polygons[:, :3] if all_triangles else polygons, np.uint32)
            if all_triangles or P.shape[1] == 3:
                corners = P.reshape(-1)
            else:
                corners = P.reshape(-1)
                offsets = np.arange(0, corners.size + 1, P.shape[1], dtype=np.uint32)
        else:
            polys = [list(p) for p in polygons]
            if all_triangles or all(len(p) == 3 for p in polys):
                corners = np.array([p[:3] for p in polys], np.int64).reshape(-1)
            else:
                sizes = np.fromiter((len(p) for p in polys), np.int64, len(polys))
                corners = np.fromiter((i for p in polys for i in p), np.int64, int(sizes.sum()))
                offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
            if corners.size and (corners.min() < 0 or corners.max() >= len(V)):
                raise ValueError("BVHTree.FromPolygons: a polygon's vertex index out of range")
            corners = np.ascontiguousarray(corners, np.uint32)
        return cls._new(V, corners, offsets, epsilon)

    @classmethod
    def _new(cls, V, corners, offsets, epsilon):
        """The tree of float64 (n, 3) `V` and uint32 `corners` (`offsets` uint32, None: every polygon a triangle)."""
        if corners.size and int(corners.max()) >= len(V):
            raise ValueError("BVHTree.FromPolygons: a polygon's vertex index out of range")
        t = object.__new__(cls)
        t._h, t._eps = None, float(epsilon)
        out = C.c_void_p()
        _call("mkr_rig_xbvh_new", V.ctypes.data, len(V), None if offsets is None else offsets.ctypes.data,
              0 if offsets is None else len(offsets), corners.ctypes.data, corners.size, float(epsilon),
              C.byref(out))
        t._h = out.value
        return t

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._h = None
            _fn("mkr_rig_xbvh_free")(h)

    def _query(self, points, directions, distance):
        p = _rows3(points, "points")
        n = len(p)
        r = None if directions is None else _rows3(directions, "directions")
        if r is not None and len(r) != n:
            raise ValueError(f"{n} origins, {len(r)} directions")
        if directions is not None and self._eps > 0.0:
            raise NotImplementedError("BVHTree.ray_cast with epsilon > 0 (Blender's sphere cast) is not reproduced")
        d = np.ascontiguousarray(np.atleast_1d(np.asarray(FLT_MAX if distance is None else distance, np.float64)))
        if d.size not in (1, n):
            raise ValueError(f"{d.size} distances for {n} queries")
        out = {"location": np.empty((n, 3)), "normal": np.empty((n, 3)), "index": np.empty(n, np.int64),
               "distance": np.empty(n)}
        _call("mkr_rig_xbvh_query", self._h, p.ctypes.data, None if r is None else r.ctypes.data, d.ctypes.data,
              d.size, n, *(out[k].ctypes.data for k in ("location", "normal", "index", "distance")))
        out["hit"] = out["index"] >= 0
        return out

    @staticmethod
    def _one(r):
        i = int(r["index"][0])
        if i < 0:
            return None, None, None, None
        return _vec(r["location"][0]), _vec(r["normal"][0]), i, float(r["distance"][0])

    def ray_cast(self, origin, direction, distance=FLT_MAX):
        """`(location, normal, index, distance)` of the first crossing within `distance`, or four Nones."""
        return self._one(self._query(_v3(origin, "BVHTree.ray_cast(origin)"),
                                     _v3(direction, "BVHTree.ray_cast(direction)"), _dist(distance)))

    def find_nearest(self, origin, distance=FLT_MAX):
        """`(location, normal, index, distance)` of the nearest point within `distance`, or four Nones."""
        return self._one(self._query(_v3(origin, "BVHTree.find_nearest(origin)"), None, _dist(distance)))

    def find_nearest_range(self, origin, distance=FLT_MAX):
        """Every TRIANGLE within `distance` (a polygon's several triangles each give a hit), in Blender's tree order."""
        p = np.ascontiguousarray(_v3(origin, "BVHTree.find_nearest_range(origin)"))
        cap = 64
        while True:
            loc, nor = np.empty((cap, 3)), np.empty((cap, 3))
            idx, dis = np.empty(cap, np.int64), np.empty(cap)
            count = C.c_size_t()
            _call("mkr_rig_xbvh_range", self._h, p.ctypes.data, _dist(distance), cap, loc.ctypes.data,
                  nor.ctypes.data, idx.ctypes.data, dis.ctypes.data, C.byref(count))
            if count.value <= cap:
                return [(_vec(loc[k]), _vec(nor[k]), int(idx[k]), float(dis[k])) for k in range(count.value)]
            cap = count.value

    def ray_cast_many(self, origins, directions, distance=None):
        return self._query(origins, directions, distance)

    def find_nearest_many(self, points, distance=None):
        return self._query(points, None, distance)

    def overlap(self, other):
        raise NotImplementedError("BVHTree.overlap: not used by the stages and not reproduced natively")


# KDTree -------------------------------------------------------------------------------------------------------------

class KDTree:
    """`mathutils.kdtree.KDTree`: `insert` then `balance`, then `find`, `find_n`, `find_range`."""
    __slots__ = ("_size", "_co", "_idx", "_n", "_h", "_balanced")

    def __init__(self, size):
        size = int(size)
        if size < 0:
            raise ValueError("negative 'size' given")
        self._size, self._n, self._h, self._balanced = size, 0, None, False
        self._co = np.zeros((size, 3), np.float64)
        self._idx = np.zeros(size, np.int64)

    def __del__(self):
        self._free()

    def _free(self):
        h = getattr(self, "_h", None)
        if h:
            self._h = None
            _fn("mkr_rig_xkd_free")(h)

    def insert(self, co, index):
        if self._n >= self._size:
            raise RuntimeError("KDTree.insert(): size exceeded")
        self._co[self._n] = np.float32(_v3(co, "KDTree.insert(co)"))
        self._idx[self._n] = int(index)
        self._n += 1
        self._balanced = False

    def balance(self):
        self._free()
        out = C.c_void_p()
        co = np.ascontiguousarray(self._co[:self._n])
        _call("mkr_rig_xkd_new", co.ctypes.data, self._n, C.byref(out))
        self._h, self._balanced = out.value, True

    def _check(self):
        if not self._balanced:
            raise RuntimeError("KDTree must be balanced before calling find()")

    def _find_n(self, points, n):
        p = _rows3(points, "points")
        slot = np.empty((len(p), n), np.int64)
        dist = np.empty((len(p), n))
        _call("mkr_rig_xkd_find_n", self._h, p.ctypes.data, len(p), n, slot.ctypes.data, dist.ctypes.data)
        return slot, dist

    def _hit(self, s, d):
        return _vec(self._co[s]), int(self._idx[s]), float(d)

    def find(self, co, filter=None):
        self._check()
        q = _v3(co, "KDTree.find(co)")
        if filter is None:
            s, d = self._find_n(q, 1)
            return (None, None, None) if s[0, 0] < 0 else self._hit(s[0, 0], d[0, 0])
        k = 1
        while True:
            s, d = self._find_n(q, min(k, self._n))
            for j in range(s.shape[1]):
                if s[0, j] >= 0 and filter(int(self._idx[s[0, j]])):
                    return self._hit(s[0, j], d[0, j])
            if k >= self._n:
                return None, None, None
            k *= 4

    def find_n(self, co, n):
        self._check()
        n = int(n)
        if n < 0:
            raise RuntimeError("negative 'n' given")
        if n == 0:
            return []
        s, d = self._find_n(_v3(co, "KDTree.find_n(co)"), n)
        return [self._hit(s[0, j], d[0, j]) for j in range(n) if s[0, j] >= 0]

    def find_range(self, co, radius):
        self._check()
        q = np.ascontiguousarray(_v3(co, "KDTree.find_range(co)"))
        cap = 64
        while True:
            s, d = np.empty(cap, np.int64), np.empty(cap)
            count = C.c_size_t()
            _call("mkr_rig_xkd_range", self._h, q.ctypes.data, float(radius), cap, s.ctypes.data, d.ctypes.data,
                  C.byref(count))
            if count.value <= cap:
                return [self._hit(s[k], d[k]) for k in range(count.value)]
            cap = count.value

    def find_n_many(self, points, n):
        self._check()
        s, d = self._find_n(points, int(n))
        ok = s >= 0
        co = np.where(ok[..., None], self._co[np.where(ok, s, 0)], np.nan)
        return {"co": co, "index": np.where(ok, self._idx[np.where(ok, s, 0)], -1), "distance": d}


# The array forms on either backend --------------------------------------------------------------------------------

def _loop(rows):
    n = len(rows)
    out = {"location": np.full((n, 3), np.nan), "normal": np.full((n, 3), np.nan),
           "index": np.full(n, -1, np.int64), "distance": np.full(n, np.nan)}
    for i, (loc, nor, idx, d) in enumerate(rows):
        if idx is not None:
            out["location"][i], out["normal"][i], out["index"][i], out["distance"][i] = loc, nor, idx, d
    out["hit"] = out["index"] >= 0
    return out


def polygons_tree(vertices, corners, offsets, epsilon=0.0):
    """`BVHTree.FromPolygons(vertices, polygons)` of polygons given flat, on either backend: `corners` every polygon's
    vertex indices in turn, `offsets` (n + 1) where each polygon's start (the last: their count). Natively the arrays go
    to the tree as they are; in Blender the polygon lists are built from them for mathutils."""
    V = np.ascontiguousarray(np.asarray(vertices, np.float64)).reshape(-1, 3)
    corners, offsets = np.asarray(corners, np.int64).ravel(), np.asarray(offsets, np.int64).ravel()
    try:
        from mathutils.bvhtree import BVHTree as Blender
    except ImportError:
        Blender = None
    if Blender is not None:
        c, o = corners.tolist(), offsets.tolist()
        return Blender.FromPolygons(V.tolist(), [c[a:b] for a, b in zip(o[:-1], o[1:])], epsilon=epsilon)
    if corners.size and corners.min() < 0:
        raise ValueError("BVHTree.FromPolygons: a polygon's vertex index out of range")
    tri = bool((np.diff(offsets) == 3).all())                  # FromPolygons' own rule: all triangles, no offsets
    return BVHTree._new(V, np.ascontiguousarray(corners, np.uint32), None if tri else offsets.astype(np.uint32),
                        epsilon)


def ray_cast_many(tree, origins, directions, distance=None):
    """Each ray's `ray_cast` (`distance` None, one, or one per ray), as arrays (see the module's docstring)."""
    if isinstance(tree, BVHTree):
        return tree.ray_cast_many(origins, directions, distance)
    o, r = _rows3(origins, "origins"), _rows3(directions, "directions")
    d = np.broadcast_to(np.asarray(FLT_MAX if distance is None else distance, np.float64), (len(o),))
    return _loop([tree.ray_cast(o[i].tolist(), r[i].tolist(), float(d[i])) for i in range(len(o))])


def find_nearest_many(tree, points, distance=None):
    """Each point's `find_nearest`, as arrays."""
    if isinstance(tree, BVHTree):
        return tree.find_nearest_many(points, distance)
    p = _rows3(points, "points")
    d = np.broadcast_to(np.asarray(FLT_MAX if distance is None else distance, np.float64), (len(p),))
    return _loop([tree.find_nearest(p[i].tolist(), float(d[i])) for i in range(len(p))])


def find_n_many(kd, points, n):
    """Each point's `find_n(point, n)`, as arrays (`index` -1 and NaN past what was found)."""
    if isinstance(kd, KDTree):
        return kd.find_n_many(points, n)
    p = _rows3(points, "points")
    n = int(n)
    out = {"co": np.full((len(p), n, 3), np.nan), "index": np.full((len(p), n), -1, np.int64),
           "distance": np.full((len(p), n), np.nan)}
    for i in range(len(p)):
        for j, (co, idx, d) in enumerate(kd.find_n(p[i].tolist(), n)):
            out["co"][i, j], out["index"][i, j], out["distance"][i, j] = co, idx, d
    return out


__all__ = ["BVHTree", "KDTree", "ray_cast_many", "find_nearest_many", "find_n_many", "FLT_MAX"]
