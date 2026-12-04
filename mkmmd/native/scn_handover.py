"""The stage's hand-over beside a saved native scene file (agreed with the bake's assembler, `Assemble`):

    <scene>/handover/meshes/<object name>/   mesh.json + mesh.bin: the mesh dump format 2 (mkmmd/blender/mesh_dump.py)
                                             of every mesh a stage made or changed (positions, topology, shape key
                                             blocks with their settings, attributes, material slots)
    <scene>/handover/materials.json          {material name: its lit record} of every material with one (`mat.lit`)
    <scene>/handover/handover.json           {"meshes": [object names], "materials": [names]}

A mesh made here (`scn_native.Made`) is written from its arrays; a part's mesh a stage wrote key blocks or attributes
to is its part's dump with those added."""

import hashlib
import json
import os

import numpy as np

DT = {np.dtype(np.float32): "<f4", np.dtype(np.uint32): "<u4", np.dtype(np.int32): "<i4", np.dtype(np.uint8): "|u1",
      np.dtype(np.int8): "|i1"}


def write(sc, path, prev=None):
    """The hand-over of the native scene `sc` into `<path>/handover/`; `prev`: the scene file `sc` was read from:
    its hand-over carries over (meshes of objects still in the scene, materials still there), this run's own
    winning per mesh and material."""
    m = sc.m
    out = os.path.join(path, "handover")
    meshes, mats = [], []
    users = {}
    for r in m._doc["objects"]:
        if r["type"] == "MESH" and r["data"]:
            users.setdefault(r["data"], []).append(r["name"])
    for kind, name in sorted(sc._handed):
        if kind != "meshes":
            continue
        for ob in users.get(name, ()):
            _mesh(sc, m.objects[ob], os.path.join(out, "meshes", ob))
            meshes.append(ob)
    lit = {}
    for mat in m.materials:
        rec = mat.lit
        if rec is not None and json.dumps(rec, sort_keys=True) != sc._lit_parts.get(mat.name):   # made or changed
            lit[mat.name] = rec
            mats.append(mat.name)
    old = os.path.join(prev, "handover") if prev else None
    if old and os.path.isfile(os.path.join(old, "handover.json")) and \
            os.path.realpath(old) != os.path.realpath(out):
        import shutil
        with open(os.path.join(old, "handover.json"), encoding="utf-8") as f:
            was = json.load(f)
        with open(os.path.join(old, "materials.json"), encoding="utf-8") as f:
            was_lit = json.load(f)
        for ob in was.get("meshes", ()):
            if ob not in meshes and ob in m.objects:
                shutil.copytree(os.path.join(old, "meshes", ob), os.path.join(out, "meshes", ob), dirs_exist_ok=True)
                meshes.append(ob)
        for n in was.get("materials", ()):
            if n not in lit and n in m.materials and n in was_lit:
                lit[n] = was_lit[n]
                mats.append(n)
    if not meshes and not mats:
        return None
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "materials.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(lit, ensure_ascii=False))     # one string: json.dump's chunked encoder is Python's
    with open(os.path.join(out, "handover.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"meshes": meshes, "materials": mats}, ensure_ascii=False))
    return {"meshes": meshes, "materials": mats}


def _mesh(sc, ob, folder):
    """One mesh object's dump (format 2)."""
    me = ob.data
    g = sc.geometry(ob)
    V = np.asarray(g.vertices, np.float32)
    ls, lt, loops = (np.asarray(x) for x in (g.loop_start, g.loop_total, g.loops))
    from .scn_native import _tri_corners
    tri, tri_face = _tri_corners(V, ls, lt, loops)
    E = np.asarray(g.edges, np.int64)
    # each corner's edge: the edge from its vertex to the next corner's
    nxt = np.arange(len(loops)) + 1
    nxt[ls + lt - 1] = ls
    pair = np.sort(np.stack([loops, loops[nxt]], 1), axis=1).astype(np.int64)
    Es = np.sort(E, axis=1)                              # an edge given as (b, a) meets its corners as (a, b)
    key = Es[:, 0] * max(len(V), 1) + Es[:, 1]
    order = np.argsort(key)
    corner_edge = order[np.searchsorted(key[order], pair[:, 0] * max(len(V), 1) + pair[:, 1])]
    made = sc._made.get(me.name)
    arrays = {"position": V, "edge_verts": E.astype(np.uint32), "corner_vert": loops.astype(np.uint32),
              "corner_edge": corner_edge.astype(np.uint32),
              "face_offsets": np.concatenate([ls, [ls[-1] + lt[-1] if len(ls) else 0]]).astype(np.uint32),
              "tri_corners": tri.astype(np.uint32), "tri_face": tri_face.astype(np.uint32),
              "corner_normal": None}
    arrays["corner_normal"], custom = _corner_normals(sc, ob, V, ls, lt, loops, made)
    start, grp, wt = g.deform                           # format 2 always has them (no weights: V+1 zeros, empty)
    arrays.update(deform_offsets=np.asarray(start, np.uint32), deform_group=np.asarray(grp, np.uint32),
                  deform_weight=np.asarray(wt, np.float32))
    attrs = []
    for n, a in g.uv.items():
        arrays[f"attr:{n}"] = np.asarray(a, np.float32)
        attrs.append({"name": n, "domain": "CORNER", "data_type": "FLOAT2", "array": f"attr:{n}"})
    if len(ls):                                         # an edge-only mesh: none in Blender's dump
        arrays["attr:material_index"] = np.asarray(g.material_index, np.int32)
        attrs.append({"name": "material_index", "domain": "FACE", "data_type": "INT", "array": "attr:material_index"})
    written = made.attributes if made is not None else sc._written_attrs.get(me.name, {})
    for n, (domain, a, *kind) in {**{k: (d, a) for k, (d, a) in g.attributes.items()}, **written}.items():
        a = np.asarray(a)
        dt = (kind[0] if kind else None) or ("FLOAT" if a.ndim == 1 else {3: "FLOAT_VECTOR", 4: "FLOAT_COLOR",
                                                                            2: "FLOAT2"}[a.shape[1]])
        arrays[f"attr:{n}"] = a.astype(np.int32 if dt == "INT" else np.float32)
        attrs.append({"name": n, "domain": domain, "data_type": dt, "array": f"attr:{n}"})
    blocks = None
    if g.shape_keys:
        key = me.shape_keys
        recs = {kb.name: kb for kb in key.key_blocks} if key is not None else {}
        names = [kb.name for kb in key.key_blocks] if key is not None else list(g.shape_keys)
        arrays["shape_key_position"] = np.stack([np.asarray(g.shape_keys.get(n, V), np.float32) for n in names])
        blocks = [{"name": n, "relative_key": recs[n].relative_key.name if n in recs else names[0],
                   "mute": bool(recs[n].mute) if n in recs else False,
                   "vertex_group": recs[n].vertex_group if n in recs else ""} for n in names]
    meta = {"format": 2, "object": ob.name, "mesh": me.name, "vertices": len(V), "edges": len(E),
            "faces": len(lt), "corners": len(loops), "triangles": len(tri),
            "normals_domain": "CORNER", "has_custom_normals": custom,
            "materials": list(g.materials), "uv_maps": list(g.uv), "uv_active": next(iter(g.uv), None),
            "uv_active_render": next(iter(g.uv), None), "shape_keys": None if blocks is None else [b["name"]
                                                                                                  for b in blocks],
            "shape_key_blocks": blocks, "vertex_groups": list(g.group_names), "attributes": attrs}
    os.makedirs(folder, exist_ok=True)
    off = 0
    spec = {}
    with open(os.path.join(folder, "mesh.bin"), "wb") as f:
        for k, a in arrays.items():
            a = np.ascontiguousarray(a)
            pad = (-off) % 16
            f.write(b"\0" * pad)
            off += pad
            spec[k] = {"offset": off, "dtype": DT[a.dtype], "shape": list(a.shape)}
            f.write(a.tobytes())
            off += a.nbytes
    meta["arrays"] = spec
    with open(os.path.join(folder, "mesh.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False))


def _corner_normals(sc, ob, V, ls, lt, loops, made):
    """(corner normals as Blender gives them back, whether they are custom): a made mesh's custom ones (per corner)
    and a part's mesh whose custom ones are its area-weighted vertex normals (the shell's
    `normals_split_custom_set_from_vertices`) through Blender's storage of custom normals (`_clnor`); a part's mesh
    its stage did not move: its part dump's own (Blender's, bit for bit)."""
    if made is not None and made.normals is not None:
        normals = np.asarray(made.normals, np.float32)
        return _kept(("made", V, ls, lt, loops, normals), lambda: _clnor(V, ls, lt, loops, normals)), True
    part = _part_normals(sc.mesh_dirs.get(ob.name), V, ls, lt, loops)
    if part is not None:
        return part
    return _kept(("area", V, ls, lt, loops), lambda: _area_clnor(V, ls, lt, loops)), True


def _area_clnor(V, ls, lt, loops):
    """`_clnor` of the area-weighted vertex normals (the shell's `normals_split_custom_set_from_vertices`)."""
    Vd = np.asarray(V, np.float64)
    P = Vd[loops]
    nxt = np.arange(len(loops)) + 1
    nxt[ls + lt - 1] = ls
    n = np.add.reduceat(np.cross(P, Vd[loops[nxt]]), ls, axis=0) if len(ls) else np.zeros((0, 3))
    vn = np.zeros_like(Vd)
    np.add.at(vn, loops, np.repeat(n, lt, axis=0) * 0.5)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    return _clnor(V, ls, lt, loops, vn.astype(np.float32), per_corner=False)


_KEPT = {}      # a digest of the inputs -> corner normals computed from them (a scene saved again: none moved)


def _kept(inputs, make):
    """`make()`, or what it gave before on inputs of the same bits (`inputs`: a tag and arrays)."""
    h = hashlib.blake2b(inputs[0].encode(), digest_size=20)
    for a in inputs[1:]:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.data)
    key = h.digest()
    got = _KEPT.get(key)
    if got is None:
        if len(_KEPT) > 512:
            _KEPT.clear()
        got = _KEPT[key] = make()
        got.flags.writeable = False
    return got


def _part_normals(folder, V, ls, lt, loops):
    """(corner_normal, has_custom_normals) of a part's mesh dump with the same positions (bits) and faces, else None."""
    if not folder or not os.path.isfile(os.path.join(folder, "mesh.json")):
        return None
    with open(os.path.join(folder, "mesh.json"), encoding="utf-8") as f:
        meta = json.load(f)
    raw = np.memmap(os.path.join(folder, "mesh.bin"), np.uint8, "r")

    def arr(k):
        a = meta["arrays"][k]
        return np.frombuffer(raw, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"])
    fo = np.concatenate([ls, [ls[-1] + lt[-1] if len(ls) else 0]])
    if (meta["arrays"]["position"]["shape"][0] != len(V) or meta["arrays"]["corner_vert"]["shape"][0] != len(loops)
            or not np.array_equal(arr("position"), np.asarray(V, np.float32))
            or not np.array_equal(arr("corner_vert"), loops) or not np.array_equal(arr("face_offsets"), fo)):
        return None
    return np.array(arr("corner_normal"), np.float32), bool(meta.get("has_custom_normals"))


# ----------------------------------------- Blender 4.2's custom normals as it stores and gives them back (mesh_normals.cc)
F = np.float32
PI = F(np.pi)
PI2 = F(np.pi * 2.0)
THR = F(1.0) - F(1e-4)


def _dot(a, b):
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _normalize(v):
    """math::normalize: v / sqrt(|v|^2) above 1e-35, else zero."""
    d = _dot(v, v)
    ok = d > F(1e-35)
    ln = np.sqrt(np.where(ok, d, F(1)))
    return np.where(ok[..., None], v / ln[..., None], F(0)).astype(F)


def _acos(x):
    """math::safe_acos_approx."""
    x = np.asarray(x, F)
    f = np.abs(x)
    m = np.where(f < F(1), F(1) - (F(1) - f), F(1)).astype(F)
    a = np.sqrt(F(1) - m) * (F(1.5707963267) + m * (F(-0.213300989) + m * (F(0.077980478) + m * F(-0.02164095))))
    return np.where(x < F(0), PI - a, a).astype(F)


def _short(v):
    """unit_float_to_short (a NaN of an invalid space: 0)."""
    return np.nan_to_num(np.floor(v * F(32767) + F(0.5))).astype(np.int32)


def _face_normals(P, ls, lt, loops):
    """Newell's method on every face (normals_calc_faces), normalize_v3 (times the reciprocal), zero -> +Z."""
    n = np.zeros((len(ls), 3), F)
    face = np.repeat(np.arange(len(ls)), lt)
    prev = np.arange(len(loops)) - 1
    prev[ls] = ls + lt - 1
    a, b = P[loops[prev]], P[loops]                    # v_prev, v_curr in face order
    for i in range(int(lt.max()) if len(lt) else 0):   # per corner position: the face sum in Blender's order
        sel = lt > i
        c = ls[sel] + i
        va, vb = a[c], b[c]
        n[sel, 0] += (va[:, 1] - vb[:, 1]) * (va[:, 2] + vb[:, 2])
        n[sel, 1] += (va[:, 2] - vb[:, 2]) * (va[:, 0] + vb[:, 0])
        n[sel, 2] += (va[:, 0] - vb[:, 0]) * (va[:, 1] + vb[:, 1])
    d = _dot(n, n)
    ok = d > F(1e-35)
    n = np.where(ok[:, None], n * (F(1) / np.sqrt(np.where(ok, d, F(1))))[:, None], F(0)).astype(F)
    n[~ok] = (0, 0, 1)
    return n, face


def _topology(P, ls, lt, loops, sharp_edges=None):
    nl = len(loops)
    prev = np.arange(nl) - 1
    prev[ls] = ls + lt - 1
    nxt = np.arange(nl) + 1
    nxt[ls + lt - 1] = ls
    a, b = loops, loops[nxt]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * (len(P) + 1) + hi
    uniq, edge, cnt = np.unique(key, return_inverse=True, return_counts=True)
    edge = edge.reshape(-1)
    # the edge's two corners (by corner order), sharp when not two, flipped, or marked
    order = np.argsort(edge, kind="stable")
    first = np.full(len(uniq), -1)
    second = np.full(len(uniq), -1)
    starts = np.searchsorted(edge[order], np.arange(len(uniq)))
    first[:] = order[starts]
    two = cnt == 2
    second[two] = order[starts[two] + 1]
    sharp = ~two
    sharp[two] |= loops[first[two]] == loops[second[two]]          # flipped winding: both corners at one vertex
    if sharp_edges is not None:
        sharp |= sharp_edges
    mate = np.where(first[edge] == np.arange(nl), second[edge], first[edge])
    return prev, nxt, edge, sharp, mate


def _clnor(P, ls, lt, loops, custom, sharp_edges=None, per_corner=True):
    """Blender's corner normals after `normals_split_custom_set` (`per_corner`, [L, 3]) or `..._from_vertices` ([V, 3])
    with `custom` on the mesh P (float32 positions), its faces (`ls` starts, `lt` sizes) and `loops`."""
    P = np.asarray(P, F)
    loops = np.asarray(loops, np.int64)
    ls, lt = np.asarray(ls, np.int64), np.asarray(lt, np.int64)
    nl = len(loops)
    fn, face = _face_normals(P, ls, lt, loops)
    prev, nxt, edge, sharp, mate = _topology(P, ls, lt, loops, sharp_edges)
    custom = np.asarray(custom, F)
    per_vert = not per_corner
    # the fan walk: from a corner, the next corner of its fan is the mate of its previous corner's edge
    step = np.where(sharp[edge[prev]], -1, mate[prev])
    # fan starts: a corner whose own edge is sharp (its fan walks until a sharp previous edge), and the first corner
    # (in corner order) of each cyclic fan
    start = sharp[edge]
    rep = np.arange(nl)
    cur = step.copy()
    cyc = np.zeros(nl, bool)
    alive = ~start
    for _ in range(64):                               # follow steps: a cycle when it comes back to itself
        ok = alive & (cur >= 0)
        rep[ok] = np.minimum(rep[ok], cur[ok])
        back = ok & (cur == np.arange(nl))
        cyc |= back
        alive &= ok & ~back
        if not alive.any():
            break
        cur[alive] = step[cur[alive]]
    start |= cyc & (rep == np.arange(nl))
    starts = np.flatnonzero(start)
    vec_org = _normalize(P[loops[nxt[starts]]] - P[loops[starts]])
    lnor = np.zeros((len(starts), 3), F)
    vprev = vec_org.copy()
    k = starts.copy()
    orig_edge = edge[starts]
    fan_of = np.full(nl, -1)
    members = []                                      # per walk position: (fan rows, corners)
    evs = [vec_org]                                   # edge vectors per walk position (NaN-free rows only used)
    ev_use = [np.ones(len(starts), bool)]
    act = np.ones(len(starts), bool)
    vcurr = vec_org.copy()
    while act.any():
        rows = np.flatnonzero(act)
        kc = k[rows]
        e = edge[prev[kc]]
        vc = _normalize(P[loops[prev[kc]]] - P[loops[kc]])
        ang = _acos(_dot(vc, vprev[rows]))
        lnor[rows] = lnor[rows] + fn[face[kc]] * ang[:, None]
        fan_of[kc] = rows
        members.append((rows, kc))
        full = np.zeros((len(starts), 3), F)
        full[rows] = vc
        use = np.zeros(len(starts), bool)
        use[rows] = e != orig_edge[rows]
        evs.append(full)
        ev_use.append(use)
        vcurr[rows] = vc
        stop = sharp[e] | (e == orig_edge[rows])
        vprev[rows] = vc
        nxt_k = mate[prev[kc]]
        act[rows[stop]] = False
        go = rows[~stop]
        k[go] = nxt_k[~stop]
    d = _dot(lnor, lnor)
    lnor = _normalize(lnor)
    # the fan's space (corner_fan_space_define)
    single = (sharp[edge[starts]] & sharp[edge[prev[starts]]])
    vec_other = vcurr
    dr, do = _dot(vec_org, lnor), _dot(vec_other, lnor)
    alpha = np.zeros(len(starts), F)
    cnt = np.zeros(len(starts), F)
    for v, u in zip(evs, ev_use):
        alpha = np.where(u, alpha + _acos(_dot(v, lnor)), alpha).astype(F)
        cnt += u
    ref_alpha = (alpha / cnt).astype(F)
    # a single corner (both edges sharp): the face normal, space from its two edges
    if single.any():
        sc = starts[single]
        lnor[single] = fn[face[sc]]
        vo = _normalize(P[loops[prev[sc]]] - P[loops[sc]])
        vec_other[single] = vo
        dr[single], do[single] = _dot(vec_org[single], lnor[single]), _dot(vo, lnor[single])
        ref_alpha[single] = (_acos(dr[single]) + _acos(do[single])) / F(2)
    bad = (np.abs(dr) >= THR) | (np.abs(do) >= THR)
    vec_ref = _normalize(vec_org - lnor * dr[:, None])
    vec_ortho = _normalize(np.cross(lnor, vec_ref).astype(F))
    proj = _normalize(vec_other - lnor * do[:, None])
    dtp = _dot(vec_ref, proj)
    beta = _acos(dtp)
    ref_beta = np.where(dtp < THR, np.where(_dot(vec_ortho, proj) < F(0), PI2 - beta, beta), PI2).astype(F)
    ref_alpha[bad] = 0
    ref_beta[bad] = 0
    if not per_vert and len(starts):            # per corner: a fan whose custom normals disagree gets sharp edges first
        fan_list = [[] for _ in starts]
        for rows, kc in members:
            for r_, c_ in zip(rows.tolist(), kc.tolist()):
                fan_list[r_].append(c_)
        uniq_edges = int(edge.max()) + 1
        mark = np.zeros(uniq_edges, bool) if sharp_edges is None else np.array(sharp_edges, bool)
        marked = False
        for fc in fan_list:
            if len(fc) < 2:
                continue
            org, pc = None, -1
            for lidx in reversed(fc):
                if org is None:
                    org = custom[lidx]
                elif _dot(org, custom[lidx]) < THR:
                    ep = edge[prev[lidx]]
                    mark[edge[pc] if edge[pc] == ep else edge[lidx]] = True
                    marked = True
                    org = custom[lidx]
                pc = lidx
            last = fc[-1]
            if _dot(org, custom[last]) < THR:
                ep = edge[prev[last]]
                mark[edge[pc] if edge[pc] == ep else edge[last]] = True
                marked = True
        if marked:
            return _clnor(P, ls, lt, loops, custom, mark, per_corner)
    # the custom normal per fan: the mean of its corners' (in walk order), encoded
    avg = np.zeros((len(starts), 3), F)
    n_in = np.zeros(len(starts), F)
    for rows, kc in members:
        avg[rows] = avg[rows] + (custom[loops[kc]] if per_vert else custom[kc])
        n_in[rows] += 1
    one = n_in < 2
    avg = np.where(one[:, None], avg, avg * (F(1) / n_in)[:, None]).astype(F)
    zero = (np.abs(lnor - avg) <= F(1e-4)).all(1) | (avg == 0).all(1)
    err = np.seterr(divide="ignore", invalid="ignore")      # an invalid space (ref 0) never reads its shorts
    cos_a = _dot(lnor, avg)
    a = _acos(cos_a)
    s0 = np.where(a > ref_alpha, _short(-(PI2 - a) / (PI2 - ref_alpha)), _short(a / ref_alpha))
    vec = _normalize(lnor * (-cos_a)[:, None] + avg)
    cos_b = _dot(vec_ref, vec)
    b = _acos(cos_b)
    b = np.where(_dot(vec_ortho, vec) < F(0), PI2 - b, b).astype(F)
    s1 = np.where(cos_b < THR, np.where(b > ref_beta, _short(-(PI2 - b) / (PI2 - ref_beta)), _short(b / ref_beta)), 0)
    np.seterr(**err)
    s0 = np.where(zero, 0, s0)
    s1 = np.where(zero, 0, s1)
    # decoded (corner_space_custom_data_to_normal)
    af = (s0.astype(F) / F(32767)).astype(F)
    al = (np.where(af > F(0), ref_alpha, PI2 - ref_alpha) * af).astype(F)
    bf = (s1.astype(F) / F(32767)).astype(F)
    be = (np.where(bf > F(0), ref_beta, PI2 - ref_beta) * bf).astype(F)
    ca, sa = np.cos(al).astype(F), np.sin(al).astype(F)
    r = lnor * ca[:, None]
    r0 = r + vec_ref * sa[:, None]
    r1 = (r + vec_ref * (sa * np.cos(be).astype(F))[:, None]) + vec_ortho * (sa * np.sin(be).astype(F))[:, None]
    res = np.where((bf == 0)[:, None], r0, r1).astype(F)
    keep = (s0 == 0) | (ref_alpha == 0) | (ref_beta == 0)
    res = np.where(keep[:, None], lnor, res)
    out = res[fan_of]
    return out
