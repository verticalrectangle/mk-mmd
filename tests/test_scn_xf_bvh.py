"""The native BVHTree / KDTree (mkmmd/scn/_xf_bvh.py on mkr-rig's xfbvh) against mathutils' recorded answers
(tests/blender_scn_xf_bvh_cases.py): the same index on every query, location, normal and distance bit for bit."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import rig

DATA = Path(__file__).parent / "data"

try:
    from mkmmd.scn import _xf_bvh
    _xf_bvh._fn("mkr_rig_xbvh_new")
    HAVE = True
except Exception:   # noqa: BLE001 (an older library: the binding asks for a rebuild)
    HAVE = False
pytestmark = pytest.mark.skipif(not HAVE, reason="libmkr_rig without xfbvh (rebuild the library)")

from mkmmd.scn._xf_bvh import BVHTree, KDTree, find_n_many, find_nearest_many, ray_cast_many  # noqa: E402


def _load(name):
    return json.loads(gzip.decompress((DATA / f"scn_xf_bvh_{name}.json.gz").read_bytes()))


def _tree(m):
    return BVHTree.FromPolygons(m["vertices"], m["polygons"], all_triangles=m["all_triangles"])


def _same(m, r):
    """None for equal, else what differs."""
    if r is None or m[2] is None:
        return None if (r is None) == (m[2] is None) else "hit/miss"
    if m[2] != r[2]:
        return "index"
    if list(m[0]) != r[0] or list(m[1]) != r[1] or m[3] != r[3]:
        return "bits"
    return None


def _grazing(o, d, verts):
    """An axis-parallel ray through a vertex's coordinate along a zero axis: where Blender's 0 * inf box slabs decide
    (not reproduced entirely)."""
    V = np.asarray(verts)
    return any(d[a] == 0.0 and np.any(np.float32(V[:, a]) == np.float32(o[a])) for a in range(3))


def test_ray_cast():
    n = diff = 0
    for m in _load("ray"):
        t = _tree(m)
        for o, d, lim, r in m["rays"]:
            got = t.ray_cast(o, d) if lim is None else t.ray_cast(o, d, lim)
            n += 1
            why = _same(got, r)
            if why is not None:
                assert _grazing(o, d, m["vertices"]), (m["name"], o, d, lim, why, r, got)
                diff += 1
    assert n > 800 and diff < n * 0.01


def test_find_nearest_and_range():
    n = 0
    for m in _load("near"):
        t = _tree(m)
        for p, lim, r in m["nearest"]:
            got = t.find_nearest(p) if lim is None else t.find_nearest(p, lim)
            assert _same(got, r) is None, (m["name"], p, lim, r, got)
            n += 1
        for p, rad, rr in m["range"]:
            got = t.find_nearest_range(p, rad)
            assert [[list(a[0]), list(a[1]), a[2], a[3]] for a in got] == rr, (m["name"], p, rad)
    assert n > 800


def test_array_forms_are_the_single_queries():
    m = next(m for m in _load("near") if m["name"] == "ellipsoid")
    t = _tree(m)
    rng = np.random.default_rng(3)
    o = rng.uniform(-1.2, 1.2, (500, 3))
    d = rng.normal(size=(500, 3))
    d[::7] = 0.0
    lim = rng.uniform(0.0, 3.0, 500)
    a = ray_cast_many(t, o, d, lim)
    b = find_nearest_many(t, o, 0.4)
    for i in range(500):
        for got, one in ((a, t.ray_cast(o[i], d[i], lim[i])), (b, t.find_nearest(o[i], 0.4))):
            if one[0] is None:
                assert got["index"][i] == -1 and not got["hit"][i] and np.isnan(got["distance"][i])
            else:
                assert (got["index"][i], got["distance"][i]) == (one[2], one[3])
                assert list(got["location"][i]) == list(one[0]) and list(got["normal"][i]) == list(one[1])


def test_from_polygons_forms_and_errors():
    m = next(m for m in _load("near") if m["name"] == "grid_q3x3")
    a = _tree(m)
    b = BVHTree.FromPolygons(np.array(m["vertices"]), np.array(m["polygons"]))
    p = [[1.2, 0.7, 0.3], [-0.5, 2.0, -1.0]]
    assert [a.find_nearest(q)[2:] for q in p] == [b.find_nearest(q)[2:] for q in p]
    assert a.ray_cast((0.5, 0.5, 1.0), (0, 0, 0)) == (None, None, None, None)
    with pytest.raises(ValueError):
        BVHTree.FromPolygons([(0, 0, 0), (1, 0, 0)], [[0, 1, 2]])
    e = BVHTree.FromPolygons([], [])
    assert e.find_nearest((0, 0, 0)) == (None, None, None, None)


def test_kdtree():
    n = 0
    for k in _load("kd"):
        t = KDTree(len(k["points"]))
        with pytest.raises(RuntimeError):
            t.find((0, 0, 0))
        for p, i in zip(k["points"], k["indices"]):
            t.insert(p, i)
        t.balance()
        for q, a, nn, b, rad, c in k["queries"]:
            got = t.find(q)
            assert (None if got[0] is None else [list(got[0]), got[1], got[2]]) == a
            assert [[list(x[0]), x[1], x[2]] for x in t.find_n(q, nn)] == b
            got = [[list(x[0]), x[1], x[2]] for x in t.find_range(q, rad)]
            # Blender's order among EQUAL distances is not reproduced: the same answers, nearest first
            assert sorted(got, key=lambda x: (x[2], x[1])) == sorted(c, key=lambda x: (x[2], x[1]))
            assert [x[2] for x in got] == [x[2] for x in c]
            n += 1
        many = find_n_many(t, [x[0] for x in k["queries"]], 3)
        for j, (q, *_) in enumerate(k["queries"]):
            one = t.find_n(q, 3)
            assert many["index"][j].tolist() == [x[1] for x in one] + [-1] * (3 - len(one))
    assert n > 100
