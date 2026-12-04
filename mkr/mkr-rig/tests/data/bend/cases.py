"""The bend fit's cases (tests/bend.rs): mkmmd/core/bend.py's numpy on seeded synthetic meshes and on a crop of the
girl base's body (CC0) with Blender's corner normals, inputs and outputs written as `<case>.json` (arrays: {offset,
dtype, shape} into `<case>.bin`).

    cd ~/mk-scratch/native/wt && PYTHONPATH=. uv run --project ~/Projects/mk-mmd --extra fast python \
        mkr/mkr-rig/tests/data/bend/cases.py GIRL_DIR

GIRL_DIR: tests/blender/bend_girl.py's output (Blender's dump of the body and its corner normals on eight shapes).

    ... cases.py --real DUMP_DIR OUT_DIR MESH[:FACES] ...

crops of a bake's bending meshes from Blender's dump of them (the bake's own dump of its bending meshes on its fit
frames) into OUT_DIR, which tests/bend.rs reads from `$MK_TRUTHDATA/bend`: meshes of a project are not kept in the
repository."""
import json
import os
import sys

import numpy as np

from mkmmd.core import bend as BD

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE


def write(name, arrays, meta):
    spec, blob = {}, bytearray()
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        blob += b"\0" * (-len(blob) % 16)
        spec[k] = {"offset": len(blob), "dtype": a.dtype.str, "shape": list(a.shape)}
        blob += a.tobytes()
    with open(os.path.join(OUT, f"{name}.bin"), "wb") as fh:
        fh.write(blob)
    with open(os.path.join(OUT, f"{name}.json"), "w") as fh:
        json.dump({**meta, "arrays": spec}, fh, indent=1)
    print(name, len(blob), "bytes")


def edges_of(cv, start, tot):
    """Edges of faces given by corners: per corner the edge to the next corner's vertex (an index), the edge count."""
    nl = len(cv)
    cpoly = np.repeat(np.arange(len(tot)), tot)
    at = np.arange(nl) - start[cpoly]
    nxt = start[cpoly] + (at + 1) % tot[cpoly]
    a, b = cv, cv[nxt]
    key = np.minimum(a, b).astype(np.int64) * (cv.max() + 1) + np.maximum(a, b)
    u, ce = np.unique(key, return_inverse=True)
    return ce.ravel().astype(np.uint32), len(u)


def case(name, rest, rest_cn, cv, ce, start, tot, sharp, smooth, shapes, rng):
    cpoly = np.repeat(np.arange(len(tot)), tot).astype(np.int64)
    cv64, ce64 = cv.astype(np.int64), ce.astype(np.int64)
    fan, nfan, smooth_e, cnext, cprev = BD.fans(cv64, cpoly, ce64, start.astype(np.int64), tot.astype(np.int64),
                                               sharp, smooth)
    args = (rest.astype(float), rest_cn.astype(float), cv64, ce64, cpoly, len(tot), fan, nfan, smooth_e, cnext, cprev,
            [(p.astype(float), n.astype(float)) for p, n in shapes])
    b = BD.fit(*args)
    # a prior: per fan one of its candidate edges, at random (the fit keeps it where about as good)
    pr = (b["ref"].copy(), b["other"].copy())
    for f in rng.choice(nfan, nfan // 2, replace=False):
        e = b["edge_far"][b["edge_fan"] == f]
        if b["ref"][f] == b["other"][f]:
            pr[0][f] = pr[1][f] = rng.choice(e)
        else:
            pr[0][f], pr[1][f] = b["other"][f], b["ref"][f]
    bp = BD.fit(*args, prior=lambda v: pr)
    # the bake's arrays with one baked vertex per corner (src = cv) and the rebuild on the last shape
    nl = len(cv)
    anyv = np.zeros(len(rest), np.int64)
    anyv[cv64[::-1]] = np.arange(nl)[::-1]
    tri = []
    for f in range(len(tot)):
        for k in range(1, tot[f] - 1):
            tri.append((f, start[f], start[f] + k, start[f] + k + 1))
    tri = np.array(tri, np.int64)
    tri_face, tris = tri[:, 0], tri[:, 1:]

    def csr(keys, n):
        return np.r_[0, np.cumsum(np.bincount(keys, minlength=n))]
    tables = {"fan": fan, "alpha": b["alpha"], "beta": b["beta"], "center": anyv[b["vertex"]], "ref": anyv[b["ref"]],
              "other": anyv[b["other"]],
              "corners": (csr(fan, nfan), np.stack([cpoly, anyv[cv64[cprev]], anyv[cv64[cnext]]],
                                                   1)[np.argsort(fan, kind="stable")].ravel()),
              "edges": (csr(b["edge_fan"], nfan), anyv[b["edge_far"]]),
              "faces": (csr(tri_face, len(tot)), np.argsort(tri_face, kind="stable"))}
    P = shapes[-1][0].astype(float)[cv64]
    nrm = BD.normals(P, tris, tables)
    u4 = np.uint32
    arrays = {"rest": rest, "rest_cn": rest_cn, "cv": cv.astype(u4), "ce": ce.astype(u4), "start": start.astype(u4),
              "tot": tot.astype(u4), "sharp": sharp.astype(np.uint8), "smooth": smooth.astype(np.uint8),
              "shape_positions": np.stack([p for p, _ in shapes]), "shape_normals": np.stack([n for _, n in shapes]),
              "fan": fan.astype(u4), "smooth_edge": smooth_e.astype(np.uint8), "next": cnext.astype(u4),
              "prev": cprev.astype(u4),
              **{f"fit_{k}": (v.astype(u4) if v.dtype.kind in "iu" else v) for k, v in b.items()},
              "prior_ref": pr[0].astype(u4), "prior_other": pr[1].astype(u4),
              **{f"prior_fit_{k}": (v.astype(u4) if v.dtype.kind in "iu" else v) for k, v in bp.items()},
              "tables_center": tables["center"].astype(u4), "tables_ref": tables["ref"].astype(u4),
              "tables_other": tables["other"].astype(u4),
              **{f"tables_{k}_{i}": tables[k][j].astype(u4) for k in ("corners", "edges", "faces")
                 for j, i in enumerate(("offsets", "items"))},
              "tris": tris.astype(u4), "normals_positions": P, "normals": nrm}
    write(name, arrays, {"vertices": len(rest), "fans": int(nfan),
                         "prior_kept": int(np.sum((bp["ref"] == pr[0]) & (bp["other"] == pr[1])))})


def synthetic(seed):
    """A bumpy grid of quads and triangles with a closed tube welded to it: open and closed fans, sharp edges, flat
    faces, faces wound the other way, edges of three faces; custom normals tilted off the fans' normals."""
    rng = np.random.default_rng(seed)
    nx, ny = 9, 7
    g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"), -1).reshape(-1, 2).astype(float)
    pos = np.c_[g * 0.1, 0.02 * rng.standard_normal(len(g))]
    faces = []
    vid = lambda i, j: i * ny + j
    for i in range(nx - 1):
        for j in range(ny - 1):
            q = [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
            if rng.random() < 0.3:
                faces += [q[:3], [q[0], q[2], q[3]]]
            else:
                faces.append(q)
    # a tube (closed fans all round), joined to the grid by a fin sharing one grid edge with a third face
    m, r = 8, 4
    base = len(pos)
    ang = np.arange(m) / m * 2 * np.pi
    for k in range(r):
        pos = np.r_[pos, np.c_[0.4 + 0.05 * np.cos(ang), 0.3 + 0.05 * np.sin(ang), np.full(m, 0.2 + 0.1 * k)]]
    for k in range(r - 1):
        for a in range(m):
            faces.append([base + k * m + a, base + k * m + (a + 1) % m, base + (k + 1) * m + (a + 1) % m,
                          base + (k + 1) * m + a])
    faces.append([vid(2, 2), vid(3, 2), base + 1])                     # a third face on a grid edge
    for f in rng.choice(len(faces) - 1, 3, replace=False):               # wound the other way
        faces[f] = faces[f][::-1]
    tot = np.array([len(f) for f in faces])
    start = np.r_[0, np.cumsum(tot)[:-1]]
    cv = np.concatenate(faces).astype(np.int64)
    ce, ne = edges_of(cv, start, tot)
    sharp = rng.random(ne) < 0.08
    smooth = rng.random(len(faces)) > 0.06
    nv = len(pos)

    def shape(t):
        p = pos.copy()
        p[:, 2] += 0.05 * np.sin(3 * p[:, 0] + t) + 0.01 * rng.standard_normal(nv)
        p[:, 0] += 0.03 * np.sin(2 * p[:, 2] + t)
        return p
    # custom normals: each corner's fan normal of the shape, tilted at random (some corners of a fan alike)
    cpoly = np.repeat(np.arange(len(tot)), tot)
    fan, nfan, smooth_e, cnext, cprev = BD.fans(cv, cpoly, ce.astype(np.int64), start, tot, sharp, smooth)

    def corner_normals(p, tilt):
        fn = BD._face_normals(p, cv, cnext, cpoly, len(tot))
        ln = BD.lnor(p, fn, cpoly, cv, cv[cprev], cv[cnext], fan, nfan)
        return BD._unit(ln[fan] + tilt)
    tilt = 0.3 * rng.standard_normal((len(cv), 3)) * (rng.random(len(cv)) < 0.7)[:, None]
    rest_cn = corner_normals(pos, tilt)
    shapes = []
    for t in range(4):
        p = shape(0.7 * t + 0.3)
        shapes.append((p, corner_normals(p, tilt + 0.02 * rng.standard_normal(tilt.shape))))
    case(f"synthetic_{seed}", pos, rest_cn, cv, ce, start, tot, sharp, smooth, shapes, rng)


def read_dump(d):
    with open(os.path.join(d, "mesh.json")) as fh:
        m = json.load(fh)
    raw = np.fromfile(os.path.join(d, "mesh.bin"), np.uint8)

    def get(k):
        a = m["arrays"][k]
        n = int(np.prod(a["shape"]))
        return np.frombuffer(raw, a["dtype"], n, a["offset"]).reshape(a["shape"])
    return m, get


def real(src, name, nface, seed, case_name=None):
    """A crop of `nface` faces round a seeded vertex of a mesh Blender dumped, with Blender's corner normals at rest and
    on the dump's frames."""
    rng = np.random.default_rng(seed)
    m, get = read_dump(os.path.join(src, f"mesh_{name}"))
    nv, nl = m["vertices"], m["corners"]
    k = len(json.load(open(os.path.join(src, "frames.json")))["frames"])
    P = np.fromfile(os.path.join(src, f"blender_{name}.positions.f32"), "<f4").reshape(k, nv, 3)
    N = np.fromfile(os.path.join(src, f"blender_{name}.normals.f32"), "<f4").reshape(k, nl, 3)
    off = get("face_offsets").astype(np.int64)
    cv_all, ce_all = get("corner_vert").astype(np.int64), get("corner_edge").astype(np.int64)
    pos = get("position")
    tot_all = np.diff(off)
    cpoly_all = np.repeat(np.arange(len(tot_all)), tot_all)
    cen = np.bincount(cpoly_all, minlength=len(tot_all))
    centroid = np.stack([np.bincount(cpoly_all, pos[cv_all, j]) for j in range(3)], 1) / cen[:, None]
    sharp_all = get("attr:sharp_edge").astype(bool) if "attr:sharp_edge" in m["arrays"] else np.zeros(m["edges"], bool)
    # round a vertex on a sharp edge, so the crop has open fans of Blender's own
    ev = get("edge_verts")
    c = ev[rng.choice(np.flatnonzero(sharp_all))][0] if sharp_all.any() else rng.integers(nv)
    faces = np.sort(np.argsort(np.linalg.norm(centroid - pos[c], axis=1))[:nface])
    corners = np.concatenate([np.arange(off[f], off[f + 1]) for f in faces])
    verts, cv = np.unique(cv_all[corners], return_inverse=True)
    edges, ce = np.unique(ce_all[corners], return_inverse=True)
    tot = tot_all[faces]
    start = np.r_[0, np.cumsum(tot)[:-1]]
    sharp_face = get("attr:sharp_face").astype(bool)[faces] if "attr:sharp_face" in m["arrays"] else np.zeros(len(faces), bool)
    case(case_name or f"real_{name}", pos[verts], get("corner_normal")[corners], cv.ravel(), ce.ravel(), start, tot,
         sharp_all[edges], ~sharp_face, [(P[i][verts], N[i][corners]) for i in range(k)], rng)


if __name__ == "__main__":
    if sys.argv[1] == "--real":
        OUT = sys.argv[3]
        os.makedirs(OUT, exist_ok=True)
        for arg in sys.argv[4:]:
            mesh, _, nface = arg.partition(":")
            real(sys.argv[2], mesh, int(nface or 300), 7)
    else:
        synthetic(1)
        real(sys.argv[1], "girl_body", 120, 7, "girl_body")
