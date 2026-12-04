"""Metrics on sampled motion: jitter, contact, penetration, clearance, foot_slide, ground, joint_limits."""
import numpy as np

from ..core import armtwist as AT
from ..core import families as FAM
from ..solvers import geom
from . import CheckError, Metric, metric

STATIC_MM = 0.01          # median speed (mm/frame) below which a chain counts as still for the jitter ratio


def _list(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _peaks(values, frames, n=5):
    order = np.argsort(-np.asarray(values))[:n]
    return sorted(int(frames[i]) for i in order)


# ---------------------------------------------------------------- jitter
@metric
class Jitter(Metric):
    name = "jitter"
    doc = ("Shake of secondary motion: bone points (heads; tails of chain ends) in the frame of a reference bone, "
           "median frame-to-frame change of velocity ('jerk') over median speed (mm per frame). Calm hair that "
           "follows the body: < 0.5; Bullet hair on a seated character: ~1.4. Use consecutive frames.")
    args = {"family": "chain family or list (hair families: " + ", ".join(sorted(FAM.HAIR_FAMILIES)) + ", ears, "
                      "tail, skirt, ...)",
            "bones": "explicit bone names instead of / besides families",
            "ref": "reference bone (default head)", "cast": "cast member (or armature)"}

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        fams, bones = _list(args.get("family") or args.get("families")), _list(args.get("bones"))
        if not fams and not bones:
            raise CheckError("jitter: give family or bones")
        if fams:
            bad = [f for f in fams if f not in FAM.FAMILIES]
            if bad:
                raise CheckError(f"jitter: unknown families {bad} (have {FAM.FAMILIES})")
            need.family(arm, *fams)
        need.bone(arm, *bones, args.get("ref", "head"))
        return {"arm": arm, "fams": fams, "bones": bones}

    def compute(self, args, ctx, data, frames, st):
        arm = st["arm"]
        names = list(dict.fromkeys(data.family(arm, st["fams"]) + data.resolve(arm, st["bones"])))
        if not names:
            raise CheckError(f"jitter: no bones in families {st['fams']}")
        if len(frames) < 4:
            raise CheckError("jitter: needs at least 4 frames")
        W, _, names = data.bones(arm, names, frames)
        Rw, _, _ = data.bones(arm, [args.get("ref", "head")], frames)
        sel = set(names)
        leaf = np.array([not any(c in sel for c in data.info(arm, n)["children"]) for n in names])
        L = np.array([data.info(arm, n)["length"] for n in names])
        pts = W[..., :3, 3].copy()
        tails = geom.apply(W, np.stack([np.zeros_like(L), L, np.zeros_like(L)], 1)[None])
        pts[:, leaf] = tails[:, leaf]
        inv = np.linalg.inv(Rw[:, 0])
        P = geom.apply(inv[:, None], pts) * 1000.0
        jerk = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=2)
        speed = np.linalg.norm(P[1:] - P[:-1], axis=2)
        jm, sm = float(np.median(jerk)), float(np.median(speed))
        ratio = jm / max(sm, 1e-6)
        fps = ctx.project.fps if ctx.project else 30.0
        per_s = [round(float(np.percentile(jerk[a:a + int(fps)], 99)), 1) for a in range(0, len(jerk), int(fps))]
        worst = [names[i] for i in np.argsort(-np.percentile(jerk, 95, axis=0))[:3]]
        detail = {"bones": len(names), "jerk_median_mm": round(jm, 4), "speed_median_mm": round(sm, 4),
                  "jerk_p95_mm": round(float(np.percentile(jerk, 95)), 2), "jerk_max_mm": round(float(jerk.max()), 1),
                  "at_frame": int(np.asarray(frames)[1:-1][int(np.argmax(jerk.max(1)))]),
                  "peak_frames": _peaks(jerk.max(1), frames[1:-1]), "worst_bones": worst,
                  "jerk_p99_per_second_mm": per_s}
        if sm < STATIC_MM:
            detail["static"] = (f"median speed {sm:.4f} mm/frame: the chain is essentially still and the ratio sits at "
                                f"Blender's float32 noise; judge it by jerk_p95_mm / peak_frames instead")
        return ratio, detail


# ---------------------------------------------------------------- contact
UNITS = {"m": 1.0, "cm": 100.0, "mm": 1000.0}


def _side(ctx, data, ref, frames, st_idx):
    if isinstance(ref, str) and ref.startswith("track:"):
        return ctx.track(ref, frames)
    return data.expr(st_idx, frames)


@metric
class Contact(Metric):
    name = "contact"
    doc = ("Distance between two tracked points per frame: a nib and its ink path, a hand and a wheel rim, feet and "
           "pedals. Value: the largest |distance| (or |difference| along one axis) over the frames where `when` holds.")
    args = {"a": "expression for point A (`mk q` syntax) or track:NAME.channel",
            "b": "expression or track:NAME.channel for point B",
            "when": "optional mask: track:NAME.channel or expression (truthy frames count)",
            "component": "x | y | z: signed difference along one world axis instead of the distance",
            "unit": "m | cm | mm (default mm)"}

    def needs(self, args, ctx, need):
        st = {}
        for k in ("a", "b", "when"):
            v = args.get(k)
            if v is None:
                if k != "when":
                    raise CheckError(f"contact: give {k}")
                continue
            if not (isinstance(v, str) and v.startswith("track:")):
                st[k] = need.expr(v)
        if args.get("unit", "mm") not in UNITS:
            raise CheckError(f"contact: unit must be one of {list(UNITS)}")
        return st

    def compute(self, args, ctx, data, frames, st):
        A = np.asarray(_side(ctx, data, args["a"], frames, st.get("a")), float).reshape(len(frames), -1)
        B = np.asarray(_side(ctx, data, args["b"], frames, st.get("b")), float).reshape(len(frames), -1)
        mask = np.ones(len(frames), bool)
        if args.get("when") is not None:
            w = np.asarray(_side(ctx, data, args["when"], frames, st.get("when")), float).reshape(len(frames))
            mask = np.nan_to_num(w, nan=0.0) > 0.5
        d = A - B
        mask &= ~np.isnan(d).any(1)
        if not mask.any():
            raise CheckError("contact: no frames where `when` holds and both points exist")
        comp = args.get("component")
        v = d[:, "xyz".index(comp)] if comp else np.linalg.norm(d, axis=1)
        v = v * UNITS[args.get("unit", "mm")]
        f = np.asarray(frames)[mask]
        vm = v[mask]
        a = np.abs(vm)
        return float(a.max()), {"frames": int(mask.sum()), "median": round(float(np.median(vm)), 3),
                                "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3),
                                "at_frame": int(f[int(np.argmax(a))]), "worst_frames": _peaks(a, f),
                                "unit": args.get("unit", "mm")}


# ---------------------------------------------------------------- penetration
def skipped_bones(rig, fams, sim=None):
    """The bones whose own collision bodies the penetration check leaves out, as the solver does: those of the chains it
    measures (families `fams`) and of every chain the member's `[sim.<cast>]` table (`sim`) simulates, its `families` or
    the solver's default (the hair families, ears and tail), whose bodies move with the strands instead of standing in
    their way (a simulated skirt's bodies are no obstacle to the hair over it). Without a sim table, the measured chains'."""
    simmed = (_list(sim.get("families")) or sorted(FAM.HAIR_FAMILIES | {"ears", "tail"})) if isinstance(sim, dict) else []
    return set(geom.Chains(rig, sorted(set(fams) | set(simmed))).chain_bones)


@metric
class Penetration(Metric):
    name = "penetration"
    doc = ("How deep chain bones (hair, ears, tails, skirts) sink into the model's own collision bodies and the "
           "scene's colliders, measured like the mk secondary-motion solver: points along each segment with the "
           "chain's radius; rest-pose overlaps and the region near each root are exempt. Value: deepest mm.")
    args = {"cast": "cast member (needs its rig.json)", "families": "chain families (default: hair + ears)",
            "radius": "{family: {scale, max}}: point radius = body radius x scale, at most max (m); "
                      "or one {scale, max} for all",
            "colliders": "scene collider specs or the name of a [colliders] set",
            "model_bodies": "collide with the model's own bodies (default true)",
            "use_masks": "honour PMX collision masks everywhere, not only near the root (default false)",
            "anchor_free": "metres near each root free of root/mask collisions (default 0.25)"}

    def needs(self, args, ctx, need):
        arm, rig = ctx.cast(args)
        if rig is None:
            raise CheckError("penetration: needs the model's rig.json (cast with rig/asset, or rig = path)")
        fams = _list(args.get("families")) or sorted(FAM.HAIR_FAMILIES | {"ears"})
        sim = (ctx.project.data.get("sim", {}).get(args["cast"]) if ctx.project and args.get("cast") else None) or None
        skip = skipped_bones(rig, fams, sim)
        rig = dict(rig, chains=[c for _, c in geom.split_chains(rig, fams)])     # as the sim stage solves them
        chains = geom.Chains(rig, fams)
        if not len(chains):
            raise CheckError(f"penetration: no chains in families {fams}")
        need.bone(arm, *chains.bones)
        if args.get("model_bodies", True):
            need.bone(arm, *[b["bone"] for b in rig["bodies"] if b.get("bone") and "geom" in b and b["bone"] not in skip])
        specs = ctx.colliders(args.get("colliders"))
        from ..solvers.strands import resolve_params
        params = resolve_params(sorted(set(chains.family)), (sim or {}).get("params") or {})
        return {"arm": arm, "rig": rig, "chains": chains, "idx": need.collider_specs(specs, arm), "params": params,
                "skip": skip}

    def compute(self, args, ctx, data, frames, st):
        arm, rig, chains = st["arm"], st["rig"], st["chains"]
        shapes = geom.Shapes()
        if args.get("model_bodies", True):
            geom.model_shapes(shapes, rig, arm, skip_bones=st["skip"])
        for it in data.colliders(st["idx"]):
            shapes.add_item(it)
        P = shapes.pack()
        labels = []
        for kind in geom.KINDS:
            for k in range(P[kind]["n"]):
                m = P[kind]["model"][k]
                labels.append(f"body:{rig['bodies'][m]['bone']}" if m is not None else P[kind]["tag"][k])
        labels.append("floor")
        rad_arg = args.get("radius")
        if rad_arg:                                      # explicit: {scale, max} or {family: {scale, max}}
            per = rad_arg if any(isinstance(v, dict) for v in rad_arg.values()) else \
                {f: rad_arg for f in set(chains.family)}
            scale = np.array([per.get(f, {}).get("scale", 1.0) for f in chains.family], float)
            rmax = np.array([per.get(f, {}).get("max", np.inf) for f in chains.family], float)
        else:                                            # what the solver used: [sim.<cast>] params over its defaults
            pr = st["params"]
            scale = np.array([pr[f]["radius"] for f in chains.family], float)
            rmax = np.array([pr[f]["radius_max"] for f in chains.family], float)
        rad = np.minimum(chains.radius * scale, rmax)
        Rs, ps, R0, p0 = data.source_frames(shapes.sources, frames)
        rest_W = geom.world(P, R0, p0)
        enable = geom.enable_matrix(chains, P, rig, rest_W, radius=rad, use_masks=bool(args.get("use_masks")),
                                    anchor_free=float(args.get("anchor_free", geom.ANCHOR_FREE)))
        X0, own, _ = chains.points()
        rr = rad[own]
        W, rest, _ = data.bones(arm, chains.bones, frames)
        D = W @ np.linalg.inv(rest)[None]                       # rest (armature space) -> posed world, per bone
        best = np.zeros(len(frames))
        worst = []
        deep = {}
        for k in range(len(frames)):
            X = geom.apply(D[k][own], X0)
            Wk = geom.world(P, Rs[k], ps[k])
            pen, sid = geom.measure(X, rr, Wk, shapes.floor_z, P, enable, own)
            j = int(np.argmax(pen))
            best[k] = pen[j]
            label = labels[sid[j]] if sid[j] >= 0 else None
            worst.append((chains.bones[own[j]], label))
            if pen[j] > 0.002:
                deep[label] = deep.get(label, 0) + 1
        k = int(np.argmax(best))
        mm = best * 1000.0
        return float(max(mm[k], 0.0)), {
            "at_frame": int(frames[k]), "bone": worst[k][0], "into": worst[k][1],
            "p95_mm": round(float(np.percentile(np.maximum(mm, 0), 95)), 3),
            "frames_over_2mm_by_shape": dict(sorted(deep.items(), key=lambda kv: -kv[1])[:5]),
            "points": int(len(X0)), "shapes": len(labels) - 1}


# ---------------------------------------------------------------- clearance
SEARCH_ITERS = 60          # ternary steps along a capsule's axis: the interval shrinks to (2/3)^60 ~ 3e-11 of it
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)        # a box's 8 corners
EDGES = np.array([(i, j) for i in range(8) for j in range(i + 1, 8)
                  if np.abs(SIGNS[i] - SIGNS[j]).sum() == 2])                                 # and its 12 edges


def _to_boxes(P, lo, hi):
    """Distance from points P (m, ..., 3) to the boxes lo..hi (m, 3)."""
    sh = (len(lo),) + (1,) * (P.ndim - 2) + (3,)
    return np.linalg.norm(P - np.clip(P, lo.reshape(sh), hi.reshape(sh)), axis=-1)


def _seg_seg(p1, q1, p2, q2):
    """Least distance between the segments p1-q1 and p2-q2 (broadcasting arrays of points; Ericson, Real-Time
    Collision Detection 5.1.9, points as segments of length 0 included)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    b, c, f = (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
    ok1, ok2 = a > 1e-18, e > 1e-18
    sa, se = np.where(ok1, a, 1.0), np.where(ok2, e, 1.0)
    den = a * e - b * b
    s = np.where(den > 1e-12 * sa * se, np.clip((b * f - c * e) / np.where(den > 0, den, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / se
    tc = np.clip(t, 0.0, 1.0)
    s = np.where(t != tc, np.clip((b * tc - c) / sa, 0.0, 1.0), s)
    s, t = (np.where(ok1 & ok2, s, np.where(ok1, np.clip(-c / sa, 0.0, 1.0), 0.0)),
            np.where(ok1 & ok2, tc, np.where(ok2, np.clip(f / se, 0.0, 1.0), 0.0)))
    return np.linalg.norm(p1 + d1 * s[..., None] - p2 - d2 * t[..., None], axis=-1)


def _capsule_gaps(A, B, lo, hi):
    """Least distance (m, K) from the segments A-B (K, 3), or one set per box (m, K, 3), to the boxes lo..hi (m, 3):
    the distance from a point of a segment to a box is convex along it, so a ternary search finds its minimum."""
    A, B = (A[None], B[None]) if A.ndim == 2 else (A, B)
    a, b = np.zeros((len(lo), A.shape[1])), np.ones((len(lo), A.shape[1]))

    def gap(t):                                                                           # (m, K) at shares t of each
        return _to_boxes(A + t[..., None] * (B - A), lo, hi)
    for _ in range(SEARCH_ITERS):
        t1, t2 = a + (b - a) / 3.0, b - (b - a) / 3.0
        left = gap(t1) <= gap(t2)                                                         # the minimum is in [a, t2]
        a, b = np.where(left, a, t1), np.where(left, t2, b)
    return gap((a + b) / 2.0)


def _box_gaps(C, Rk, h, lo, hi):
    """Least distance (m, K) between the boxes C, Rk (K, 3), (K, 3, 3) of half sizes h (K, 3) and the axis-aligned
    boxes lo..hi (m, 3); 0 where they overlap. Between two disjoint convex polyhedra it is reached from a corner of
    one to the other or between an edge of each; they overlap when no separating axis exists (the 3 + 3 face normals
    and the 9 cross products of their edges)."""
    V = C[:, None] + np.einsum("kij,knj->kni", Rk, SIGNS[None] * h[:, None])              # (K, 8, 3) corners
    U = (lo + hi)[:, None] / 2.0 + SIGNS[None] * ((hi - lo) / 2.0)[:, None]               # (m, 8, 3)
    d = _to_boxes(np.broadcast_to(V[None], (len(lo),) + V.shape), lo, hi).min(2)
    loc = np.einsum("kji,mknj->mkni", Rk, U[:, None] - C[None, :, None])                  # U in each box's frame
    d = np.minimum(d, np.linalg.norm(loc - np.clip(loc, -h[None, :, None], h[None, :, None]), axis=-1).min(2))
    ev, eu = V[:, EDGES], U[:, EDGES]                                                     # (K, 12, 2, 3), (m, 12, 2, 3)
    d = np.minimum(d, _seg_seg(ev[None, :, :, None, 0], ev[None, :, :, None, 1],
                               eu[:, None, None, :, 0], eu[:, None, None, :, 1]).min((2, 3)))
    ax = np.concatenate([np.broadcast_to(np.eye(3)[None], Rk.shape), Rk.transpose(0, 2, 1),
                         np.cross(np.eye(3)[None, :, None], Rk.transpose(0, 2, 1)[:, None]).reshape(-1, 9, 3)], 1)
    n = np.linalg.norm(ax, axis=2, keepdims=True)
    ax = np.where(n > 1e-9, ax / np.maximum(n, 1e-12), 0.0)                               # (K, 15, 3); 0: parallel edges
    gap = np.abs(np.einsum("mki,kai->mka", C[None] - ((lo + hi) / 2.0)[:, None], ax))
    ra = np.einsum("mi,kai->mka", (hi - lo) / 2.0, np.abs(ax))
    rb = np.einsum("kj,kaj->ka", h, np.abs(np.einsum("kai,kij->kaj", ax, Rk)))[None]
    apart = (gap > ra + rb + 1e-12).any(2)
    return np.where(apart, d, 0.0)


def _box_gaps_rows(Ws, fr, lo, hi):
    """`_box_gaps` of many frames at once (box row n against the boxes of `Ws[fr[n]]`: (C, Rk, h) per frame), the
    same arithmetic row by row: each frame's own corners and axes, then every row's pairs together."""
    V, AX, RB = [], [], []
    for C, Rk, h in Ws:
        V.append(C[:, None] + np.einsum("kij,knj->kni", Rk, SIGNS[None] * h[:, None]))
        ax = np.concatenate([np.broadcast_to(np.eye(3)[None], Rk.shape), Rk.transpose(0, 2, 1),
                             np.cross(np.eye(3)[None, :, None], Rk.transpose(0, 2, 1)[:, None]).reshape(-1, 9, 3)], 1)
        n = np.linalg.norm(ax, axis=2, keepdims=True)
        ax = np.where(n > 1e-9, ax / np.maximum(n, 1e-12), 0.0)
        AX.append(ax)
        RB.append(np.einsum("kj,kaj->ka", h, np.abs(np.einsum("kai,kij->kaj", ax, Rk))))
    C = np.stack([w[0] for w in Ws])[fr]                                                 # (m, K, 3)
    Rk = np.stack([w[1] for w in Ws])[fr]                                                # (m, K, 3, 3)
    h = np.stack([w[2] for w in Ws])[fr]
    V, ax, rb = np.stack(V)[fr], np.stack(AX)[fr], np.stack(RB)[fr]
    U = (lo + hi)[:, None] / 2.0 + SIGNS[None] * ((hi - lo) / 2.0)[:, None]               # (m, 8, 3)
    d = _to_boxes(V, lo, hi).min(2)
    loc = np.einsum("mkji,mknj->mkni", Rk, U[:, None] - C[:, :, None])
    d = np.minimum(d, np.linalg.norm(loc - np.clip(loc, -h[:, :, None], h[:, :, None]), axis=-1).min(2))
    gap = np.abs(np.einsum("mki,mkai->mka", C - ((lo + hi) / 2.0)[:, None], ax))
    ra = np.einsum("mi,mkai->mka", (hi - lo) / 2.0, np.abs(ax))
    apart = (gap > ra + rb + 1e-12).any(2)
    # an edge pair is no nearer than the boxes' bounds are: measured only where that could lower d (apart pairs)
    near = np.linalg.norm(np.maximum(np.maximum(V.min(2) - hi[:, None], lo[:, None] - V.max(2)), 0.0), axis=-1)
    i, k = np.nonzero(apart & (near < d))
    if len(i):
        ev, eu = V[i, k][:, EDGES], U[i][:, EDGES]                                        # (n, 12, 2, 3) each
        d[i, k] = np.minimum(d[i, k], _seg_seg(ev[:, :, None, 0], ev[:, :, None, 1],
                                               eu[:, None, :, 0], eu[:, None, :, 1]).min((1, 2)))
    return np.where(apart, d, 0.0)


def body_gaps(W, lo, hi):
    """Gaps (m, K) in metres between m axis-aligned boxes lo..hi (m, 3) and every shape of world geometry `W`
    (geom.world of a model's own bodies, the K shapes in labels order): the least distance from the box to the shape's
    core less its radius (a sphere's or capsule's, a box's rounding), exact. Negative: the shape reaches into the box
    (when their cores overlap the gap is minus the radius, not the depth)."""
    return body_gaps_rows([W], np.zeros(len(lo), int), lo, hi)


def body_gaps_rows(Ws, fr, lo, hi):
    """`body_gaps` of many frames at once: box row n (lo, hi (n, 3)) against the shapes of world geometry
    `Ws[fr[n]]` (one `geom.world` per frame), the same values row by row."""
    W = Ws[0]
    if "cylinder" in W:
        raise CheckError("clearance: a cylinder is a scene collider, never a model's body")
    one = len(Ws) == 1
    out = []
    if "sphere" in W:
        Cs, Rs = W["sphere"]
        if one:
            Cs, Rs = np.broadcast_to(Cs[None], (len(lo),) + Cs.shape), Rs[None]
        else:
            Cs, Rs = np.stack([w["sphere"][0] for w in Ws])[fr], np.stack([w["sphere"][1] for w in Ws])[fr]
        out.append(_to_boxes(Cs, lo, hi) - Rs)
    if "capsule" in W:
        A, B, Rc = W["capsule"]
        if one:
            Rc = Rc[None]
        else:
            A, B, Rc = (np.stack([w["capsule"][j] for w in Ws])[fr] for j in range(3))
        out.append(_capsule_gaps(A, B, lo, hi) - Rc)
    if "box" in W:
        C, Rk, half, rnd = W["box"]
        if one:
            out.append(_box_gaps(C, Rk, np.maximum(half - rnd[:, None], 0.0), lo, hi) - rnd[None])
        else:
            rows = [(w["box"][0], w["box"][1], np.maximum(w["box"][2] - w["box"][3][:, None], 0.0)) for w in Ws]
            out.append(_box_gaps_rows(rows, fr, lo, hi) - np.stack([w["box"][3] for w in Ws])[fr])
    return np.concatenate(out, 1) if out else np.zeros((len(lo), 0))


@metric
class Clearance(Metric):
    name = "clearance"
    doc = ("How close things that fly past a character come to it: the world bounds of each object named (names or "
           "fnmatch patterns, e.g. a lyric entry's words `words_l*`), on the frames it has geometry, against the "
           "character's own collision bodies (rig.json). Value: the least gap over frames and objects, metres "
           "(negative: into a body); detail: which object, on which frame, nearest which body.")
    args = {"cast": "cast member (needs its rig.json)", "objects": "object names or fnmatch patterns (required)"}
    default_min = 0.0

    def needs(self, args, ctx, need):
        arm, rig = ctx.cast(args)
        if rig is None:
            raise CheckError("clearance: needs the model's rig.json (cast with rig/asset, or rig = path)")
        pats = _list(args.get("objects"))
        if not pats:
            raise CheckError("clearance: give `objects` (names or fnmatch patterns of the things that fly past)")
        need.obj(*pats)
        need.bone(arm, *[b["bone"] for b in rig["bodies"] if b.get("bone") and "geom" in b])
        return {"arm": arm, "rig": rig, "pats": pats}

    def compute(self, args, ctx, data, frames, st):
        from fnmatch import fnmatchcase
        arm, rig = st["arm"], st["rig"]
        names = [n for n in data.meta["objects"] if any(fnmatchcase(n, p) for p in st["pats"])]
        if not names:
            raise CheckError(f"clearance: no object matches {st['pats']}")
        shapes = geom.Shapes()
        geom.model_shapes(shapes, rig, arm)
        P = shapes.pack()
        labels = [f"body:{rig['bodies'][P[k]['model'][i]]['bone']}" for k in geom.KINDS for i in range(P[k]["n"])]
        if not labels:
            raise CheckError(f"clearance: {arm} has no collision bodies with a bone in its rig.json")
        Rs, ps, _, _ = data.source_frames(shapes.sources, frames)
        cols = [data.meta["objects"].index(n) for n in names]
        boxes = data.z["obj_bbox"][data.rows(frames)][:, cols]                 # (F, m, 2, 3)
        live = (boxes[:, :, 1] - boxes[:, :, 0]).max(2) > 0               # (F, m): the object has geometry then
        if not live.any():
            raise CheckError(f"clearance: none of {len(names)} object(s) has geometry on the frames checked")
        ks, js = np.nonzero(live)                          # every (frame, object) with geometry, frame by frame
        fk = np.unique(ks)
        g = body_gaps_rows([geom.world(P, Rs[k], ps[k]) for k in fk], np.searchsorted(fk, ks), boxes[ks, js, 0],
                           boxes[ks, js, 1])
        n, i = np.unravel_index(int(np.argmin(g)), g.shape)   # the first least: the earliest frame's, as frame by frame
        best, where = float(g[n, i]), (names[js[n]], int(frames[ks[n]]), labels[i])
        return round(best, 4), {"object": where[0], "at_frame": where[1], "body": where[2], "objects": len(names),
                                "object_frames": int(live.sum())}


# ---------------------------------------------------------------- foot slide
def _heel(W, rest, A0, floor):
    """(F, 3): the point of a foot's sole under its ankle, carried by the ankle bone (world matrices `W` (F, 4, 4), rest
    matrix `rest` in armature space, `A0` the armature's world matrix on the first frame): on the floor at rest."""
    w = A0[:3, :3] @ rest[:3, 3] + A0[:3, 3]
    w[2] = floor
    Ai = np.linalg.inv(A0)
    return (W @ (np.linalg.inv(rest) @ np.append(Ai[:3, :3] @ w + Ai[:3, 3], 1.0)))[:, :3]


@metric
class FootSlide(Metric):
    name = "foot_slide"
    doc = ("Feet sliding while planted: horizontal speed of ankles/toes on frames where they rest near the floor "
           "and barely move vertically. An ankle is judged by what of its foot is down: the point of the sole under the "
           "ankle, or the ball of the foot (the toes' joint, where the model has that bone), so a heel lifting about "
           "planted toes (a soft free leg, a spin on the toes) is not a slide. Value: the 95th percentile speed in mm "
           "per frame over planted frames. Speeds "
           "are taken between consecutive frames only, so `frames` may have gaps (the stops of a dance, say).")
    args = {"cast": "cast member (or armature)", "points": "bones (default ankle.L ankle.R toe.L toe.R)",
            "floor": "floor height (m, default 0)", "tolerance": "how far above its rest height a point still "
                                                                 "counts as planted (m, default 0.015)"}

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        pts = _list(args.get("points")) or ["ankle.L", "ankle.R", "?toe.L", "?toe.R"]
        soles = {p: "?toe." + p[-1] for p in pts if p.lstrip("?")[:-1] == "ankle."}
        need.bone(arm, *dict.fromkeys([*pts, *soles.values()]))
        return {"arm": arm, "pts": pts, "soles": soles}

    def compute(self, args, ctx, data, frames, st):
        W, rest, names = data.bones(st["arm"], st["pts"], frames)
        A = data.arm_world(st["arm"], frames)
        pos = W[..., :3, 3]
        rest_w = geom.apply(A[0][None], rest[:, :3, 3])        # rest heights in world, armature at frame 0
        floor = float(args.get("floor", 0.0))
        tol = float(args.get("tolerance", 0.015))
        hz = rest_w[:, 2] - floor
        f = np.asarray(frames)
        adjacent = np.diff(f) == 1                              # a gap in `frames` is not a frame's motion
        runs = np.split(np.arange(len(f)), np.flatnonzero(~adjacent) + 1)
        toes = {}                    # an ankle's bone: (its toes' joint over the frames, that joint's rest height); None: no toes
        for a, t in st.get("soles", {}).items():
            for n in data.resolve(st["arm"], [a]):
                toes[n] = None
                if data.has(st["arm"], t):
                    Wt, rt, _ = data.bones(st["arm"], [t], frames)
                    toes[n] = (Wt[:, 0, :3, 3], float((A[0][:3, :3] @ rt[0, :3, 3] + A[0][:3, 3])[2]) - floor)
        out, worst, at = {}, 0.0, None
        for j, n in enumerate(names):
            P, up, base = pos[:, j][:, None], (pos[:, j, 2] - floor)[:, None], hz[j]     # the bone's own head, near its rest
            if n in toes:                                       # an ankle: the sole under it or the ball of the foot (the
                heel = _heel(W[:, j], rest[j], A[0], floor)     # toes' joint), whichever is down
                P, up, base = heel[:, None], (heel[:, 2] - floor)[:, None], 0.0
                if toes[n] is not None:
                    ball, rest_up = toes[n]
                    P, up = np.stack([heel, ball], 1), np.stack([heel[:, 2] - floor, ball[:, 2] - floor - rest_up], 1)
            low, z = up.argmin(1), up.min(1)
            vz = np.zeros(len(z))
            for r in runs:
                if len(r) > 1:
                    vz[r] = np.abs(np.gradient(z[r])) * 1000.0
            planted = (z < base + tol) & (vz < 2.0)
            step = np.linalg.norm(np.diff(P[..., :2], axis=0), axis=2) * 1000.0
            h = np.where(low[1:] == low[:-1], step[np.arange(len(step)), low[1:]], step.min(1))   # heel to ball: either
            pl = planted[1:] & planted[:-1] & adjacent
            if pl.sum() < 3:
                out[n] = {"planted_frames": int(pl.sum())}
                continue
            p95 = float(np.percentile(h[pl], 95))
            if p95 >= worst:
                worst, at = p95, int(np.asarray(frames)[1:][int(np.argmax(np.where(pl, h, 0.0)))])
            out[n] = {"planted_frames": int(pl.sum()), "p95_mm_per_frame": round(p95, 3),
                      "max_mm_per_frame": round(float(h[pl].max()), 3),
                      "worst_frames": _peaks(np.where(pl, h, 0.0), frames[1:])}
        out["at_frame"] = at
        return worst, out


# ---------------------------------------------------------------- ground
WALL = 0.2                # a triangle whose normal is flatter than this (its z part) is a wall, not ground
REACH = 0.25              # m: the ground under a point is the highest surface no more than this above it


def surface_height(V, T, pts, reach=REACH):
    """The height of the ground under each of `pts` (n, 3): of the triangles `T` of the vertices `V` that are not walls,
    the highest surface straight above or below the point and no more than `reach` over it (a ceiling or a table top
    overhead is not what a foot stands on); -inf where there is none."""
    V, pts = np.asarray(V, float), np.asarray(pts, float)
    tri = V[np.asarray(T, int)]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    tri = tri[(ln > 1e-12) & (np.abs(nrm[:, 2]) > WALL * np.maximum(ln, 1e-12))]
    out = np.full(len(pts), -np.inf)
    if not len(tri) or not len(pts):
        return out
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    tri = tri[(tri[..., 0].max(1) >= lo[0]) & (tri[..., 0].min(1) <= hi[0])
              & (tri[..., 1].max(1) >= lo[1]) & (tri[..., 1].min(1) <= hi[1])]
    for a, b, c in tri:                                         # few after the box test: the patch under the feet
        v0, v1, p = (b - a)[:2], (c - a)[:2], pts[:, :2] - a[:2]
        den = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(den) < 1e-14:
            continue
        u = (p[:, 0] * v1[1] - p[:, 1] * v1[0]) / den
        w = (v0[0] * p[:, 1] - v0[1] * p[:, 0]) / den
        z = a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2])
        on = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9) & (z <= pts[:, 2] + reach)
        out = np.where(on & (z > out), z, out)
    return out


@metric
class Ground(Metric):
    name = "ground"
    doc = ("Feet under the ground: how deep the skin of a character's feet (what its ankle and toe bones carry) goes "
           "under the surface of what it stands on, read straight down at every vertex on every frame: the deepest (mm). "
           "The ground is a set's or a prop's geometry as a render shows it (a studio sweep's floor and the cove it "
           "curves up into, a stage, a slope), so a step back into a cove counts as what it is. A few millimetres is a "
           "sole pressed on the floor.")
    args = {"cast": "cast member (or armature)", "ground": "the set or prop stood on: its root's name, or a list",
            "reach": f"m: a surface more than this above a foot's vertex is not its ground (default {REACH})"}
    default_max = 10.0

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        if not args.get("ground"):
            raise CheckError("ground: give `ground`, the set or prop the feet stand on (its root's name, or a list)")
        regions = {f"foot.{s}": {"bones": [f"ankle.{s}"], "stop": []} for s in ("L", "R")}
        need.bone(arm, "ankle.L", "ankle.R")                    # the armature's own frames come with its bones
        return {"arm": arm, "skin": need.skin(arm, regions), "mesh": need.mesh(prop=_list(args["ground"]))}

    def compute(self, args, ctx, data, frames, st):
        m = data.mesh(st["mesh"])
        sk = data.skin(st["skin"], frames)
        A = data.arm_world(st["arm"], frames)
        own = np.flatnonzero(sk["region"] >= 0)
        if not len(own):
            raise CheckError("ground: no skin on the ankle and toe bones (a model without feet?)")
        reach = float(args.get("reach", REACH))
        deep = np.zeros(len(frames))
        side = [""] * len(frames)
        for k in range(len(frames)):
            X = geom.apply(A[k][None], sk["posed"][k][own])     # the skin is in the armature's space
            ok = np.isfinite(X).all(1)
            if not ok.any():
                continue
            d = surface_height(m["vertices"], m["triangles"], X[ok], reach) - X[ok][:, 2]
            j = int(np.argmax(d))
            deep[k] = max(float(d[j]), 0.0) if np.isfinite(d[j]) else 0.0
            side[k] = sk["regions"][int(sk["region"][own[ok][j]])]
        k = int(np.argmax(deep))
        mm = deep * 1000.0
        return float(mm[k]), {"at_frame": int(frames[k]), "foot": side[k], "p95_mm": round(float(np.percentile(mm, 95)), 2),
                              "frames_over_10mm": int((mm > 10.0).sum()), "worst_frames": _peaks(mm, frames),
                              "ground": m["names"], "vertices": int(len(own))}



# ---------------------------------------------------------------- joint limits
def _signed(t, s, b):
    """Signed bend of segment s relative to t toward direction b (deg), and its sideways deviation (deg)."""
    tn = t / np.linalg.norm(t, axis=1, keepdims=True)
    sn = s / np.linalg.norm(s, axis=1, keepdims=True)
    bp = b - np.sum(b * tn, 1, keepdims=True) * tn
    bp /= np.maximum(np.linalg.norm(bp, axis=1, keepdims=True), 1e-9)
    h = np.cross(tn, bp)
    bend = np.degrees(np.arctan2(np.sum(sn * bp, 1), np.sum(sn * tn, 1)))
    side = np.degrees(np.arcsin(np.clip(np.sum(sn * h, 1), -1, 1)))
    return bend, side


def _swing_twist(R, axis):
    """Swing angle (deg) of rotations R (F,3,3) away from per-frame unit axes (F,3) and twist (deg) about them."""
    q = geom.mat_to_quat(R)
    proj = np.sum(q[:, 1:] * axis, 1)
    tw = np.degrees(2 * np.arctan2(np.abs(proj), np.abs(q[:, 0])))
    tw = np.where(tw > 180, 360 - tw, tw)
    moved = np.einsum("fij,fj->fi", R, axis)
    sw = np.degrees(np.arccos(np.clip(np.sum(moved * axis, 1), -1, 1)))
    return sw, tw


LIMITS = {"elbow_fold": (0.0, 170.0), "elbow_back": (0.0, 20.0), "knee_bend": (-8.0, 165.0),
          "knee_side": (-20.0, 20.0), "wrist": (0.0, 110.0), "neck_swing": (0.0, 75.0), "neck_twist": (0.0, 85.0),
          "spine_swing": (0.0, 75.0), "spine_twist": (0.0, 60.0), "forearm_twist": AT.FOREARM, "arm_twist": AT.UPPER}


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _spans(over, frames, n=10):
    """The runs of consecutive checked frames over a limit, the n worst in time order: [[first, last, worst frame,
    degrees over there], ...]."""
    out, start = [], None
    for k, bad in enumerate(np.append(over > 0, False)):
        if bad and start is None:
            start = k
        elif not bad and start is not None:
            j = start + int(np.argmax(over[start:k]))
            out.append([int(frames[start]), int(frames[k - 1]), int(frames[j]), round(float(over[j]), 1)])
            start = None
    return sorted(sorted(out, key=lambda s: -s[3])[:n])




@metric
class JointLimits(Metric):
    name = "joint_limits"
    doc = ("Anatomy: elbows do not fold through themselves or bend backward, knees bend one way and not sideways, "
           "wrists, neck and spine stay in ranges professional MMD motions keep to, and the arms turn about themselves "
           "no further than a human arm does (mkmmd.core.armtwist: the hand about the forearm against the elbow, "
           "pronation and supination from the rest's mid-prone roll; the upper arm about itself against the chest, its "
           "external bound widening as the arm rises above level). Angles come from the pose (bones rotated relative to "
           "their rest pose; MMD models face -Y at rest). Value: the worst excess over a limit in degrees (0 = all "
           "inside).")
    args = {"cast": "cast member (or armature)", "limits": "override {name: [lo, hi]}: " + ", ".join(LIMITS),
            "sides": "L R (default both)"}

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        sides = _list(args.get("sides")) or ["L", "R"]
        names = ["lower_body", "upper_body", "?upper_body2", "neck", "head"]
        for s in sides:
            names += [f"arm.{s}", f"?arm_twist.{s}", f"elbow.{s}", f"wrist.{s}", f"?middle1.{s}", f"leg.{s}",
                      f"knee.{s}", f"ankle.{s}"]
        need.bone(arm, *names)
        return {"arm": arm, "sides": sides}

    def compute(self, args, ctx, data, frames, st):
        arm = st["arm"]
        lim = dict(LIMITS)
        lim.update({k: tuple(v) for k, v in (args.get("limits") or {}).items()})
        A = data.arm_world(arm, frames)[:, :3, :3]
        A = A / np.linalg.norm(A, axis=1, keepdims=True)

        def get(n):
            W, rest, _ = data.bones(arm, [n], frames)
            Rw = geom.unscaled(W[:, 0])[:, :3, :3]
            R0 = geom.unscaled(rest[0])[:3, :3]
            delta = Rw @ R0.T @ np.linalg.inv(A)                  # world rotation of the bone since rest
            return W[:, 0, :3, 3], delta

        def turn(n):
            """Posed world rotations (F, 3, 3), the rest one and the rest head (armature space) of bone n."""
            W, rest, _ = data.bones(arm, [n], frames)
            return geom.unscaled(W[:, 0])[:, :3, :3], geom.unscaled(rest[0])[:3, :3], rest[0, :3, 3]

        chest = "upper_body2" if data.has(arm, "?upper_body2") else "upper_body"
        P_ch, R_ch, _ = turn(chest)
        down = np.einsum("fij,j->fi", P_ch @ R_ch.T, np.array(AT.DOWN))      # the chest's down as it stands
        fwd = np.einsum("fij,j->fi", A, np.array([0.0, -1.0, 0.0]))
        series, widen = {}, {}
        for s in st["sides"]:
            sh, _ = get(f"arm.{s}")
            el, _ = get(f"elbow.{s}")
            wr, _ = get(f"wrist.{s}")
            hinge = f"arm_twist.{s}" if data.has(arm, f"?arm_twist.{s}") else f"arm.{s}"
            _, dh = get(hinge)
            b = np.einsum("fij,fj->fi", dh, fwd)
            t, u = el - sh, wr - el
            cosf = np.sum(t * u, 1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(u, axis=1) + 1e-12)
            series[f"elbow_fold.{s}"] = np.degrees(np.arccos(np.clip(cosf, -1, 1)))
            # hyperextension only where the bend is clearly in the plane of the upper arm's front: MMD motions often
            # put upper-arm rotation into the elbow (a ball joint in MMD rigs), so out-of-plane bends are normal
            bend, side = _signed(t, u, b)
            series[f"elbow_back.{s}"] = np.where((np.abs(side) < 30) & (bend < 0) & (bend > -90), -bend, 0.0)
            if data.has(arm, f"?middle1.{s}"):
                mid, _ = get(f"middle1.{s}")
                f1, f2 = wr - el, mid - wr
                cosang = np.sum(f1 * f2, 1) / (np.linalg.norm(f1, axis=1) * np.linalg.norm(f2, axis=1) + 1e-12)
                series[f"wrist.{s}"] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            # how far the arm turns about itself (mkmmd.core.armtwist): the hand about the forearm against the elbow,
            # the upper arm's distal bone about its length against the chest, each against the rest pose
            P_el, R_el, h_el = turn(f"elbow.{s}")
            P_wr, R_wr, h_wr = turn(f"wrist.{s}")
            P_up, R_up, _ = turn(hinge)
            h_sh = turn(f"arm.{s}")[2]
            series[f"forearm_twist.{s}"] = AT.relative_twist(P_el, R_el, P_wr, R_wr, _unit(h_wr - h_el), s)
            series[f"arm_twist.{s}"] = AT.relative_twist(P_ch, R_ch, P_up, R_up, _unit(h_el - h_sh), s)
            elev = np.array([AT.elevation(up_dir, dn) for up_dir, dn in zip(el - sh, down)])
            widen[f"arm_twist.{s}"] = (elev, np.array([AT.upper_limits(e)[1] - AT.UPPER[1] for e in elev]))
            hip, dl = get(f"leg.{s}")
            kn, _ = get(f"knee.{s}")
            an, _ = get(f"ankle.{s}")
            back = np.einsum("fij,fj->fi", dl, -fwd)
            kb, ks = _signed(kn - hip, an - kn, back)
            series[f"knee_bend.{s}"], series[f"knee_side.{s}"] = kb, ks
        _, d_up = get("upper_body2" if data.has(arm, "?upper_body2") else "upper_body")
        _, d_head = get("head")
        _, d_low = get("lower_body")
        _, d_ub = get("upper_body")
        up = np.einsum("fij,j->fi", A, np.array([0.0, 0.0, 1.0]))   # the model's rest up, in world, per frame
        rel = np.einsum("fji,fjk->fik", d_up, d_head)            # head relative to the chest
        series["neck_swing"], series["neck_twist"] = _swing_twist(rel, up)
        rel = np.einsum("fji,fjk->fik", d_low, d_ub)
        series["spine_swing"], series["spine_twist"] = _swing_twist(rel, up)
        worst, detail, at = 0.0, {}, None
        for key, v in series.items():
            lo, hi = lim[key.split(".")[0]]
            top = hi + widen[key][1] if key in widen else hi      # the upper arm: its external bound widens above level
            over = np.maximum(v - top, 0) + np.maximum(lo - v, 0)
            entry = {"min": round(float(v.min()), 1), "max": round(float(v.max()), 1), "limits": [lo, hi]}
            if over.max() > 0:
                k = int(np.argmax(over))
                entry["over_deg"] = round(float(over.max()), 1)
                entry["frames"] = [int(f) for f in np.asarray(frames)[over > 0][:10]]
                entry["at_frame"] = int(np.asarray(frames)[k])
                entry["spans"] = _spans(over, frames)
                if key in widen:
                    entry["elevation_deg"] = round(float(widen[key][0][k]), 1)
                if float(over.max()) > worst:
                    worst, at = float(over.max()), (key, int(np.asarray(frames)[k]))
            detail[key] = entry
        detail["at_frame"] = at[1] if at else None
        detail["worst"] = at[0] if at else None
        return worst, detail


@metric
class Stillness(Metric):
    name = "stillness"
    doc = ("A body that stands like a statue: the share of frames on which a part turns less than a breath from the "
           "frame before, in the world (percent). Hands and a face that move over a chest that does not read as "
           "stiff, however good the hands are: a held pose should drift, a standing body shift its weight (perform's "
           "`groove`), a lean run past its end and settle. Turning is taken between consecutive frames only, and a "
           "walk or a turn of the whole body counts as moving. Value: the percent of frames `bone` is still; detail: "
           "the longest still run in frames and where it starts.")
    args = {"cast": "cast member (or armature)", "bone": "the part watched (default upper_body2, else upper_body)",
            "under": "degrees a frame under which it counts as still (default 0.05)"}
    default_max = 40.0

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        bones = [args["bone"]] if args.get("bone") else ["?upper_body2", "upper_body"]
        need.bone(arm, *bones)
        return {"arm": arm, "bones": bones}

    def compute(self, args, ctx, data, frames, st):
        bone = next(b for b in st["bones"] if data.has(st["arm"], b))
        R = data.bones(st["arm"], [bone.lstrip("?")], frames)[0][:, 0, :3, :3]
        R = R / np.linalg.norm(R, axis=1, keepdims=True)                 # the armature's scale is no turn
        f = np.asarray(frames)
        cos = (np.einsum("fij,fij->f", R[:-1], R[1:]) - 1.0) / 2.0        # the trace of the turn between two frames
        turn = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))[np.diff(f) == 1]
        if not len(turn):
            raise CheckError("stillness: needs consecutive frames")
        still = turn < float(args.get("under", 0.05))
        run = best = start = 0
        for i, s in enumerate(still):
            run = run + 1 if s else 0
            if run > best:
                best, start = run, i - run + 1
        return 100.0 * float(still.mean()), {"bone": bone.lstrip("?"), "frames": int(len(turn)),
                                             "mean_deg": round(float(turn.mean()), 3), "longest_frames": int(best),
                                             "at_frame": int(f[1:][np.diff(f) == 1][start]) if best else None}


@metric
class ArmSweep(Metric):
    name = "arm_sweep"
    doc = ("Arms that flap across the body: how far a forearm sweeps from side to side, the angle it points out of the "
           "plane that cuts the chest in two halves (out to its own side +, in across the body -), the range over the "
           "frames (degrees, the larger arm's). An arm that hangs and swings with a walk goes forward and back with "
           "its elbow behind it and hardly sweeps (10 to 15); one whose elbow is held out to the side folds its "
           "forearm in across the body and out again with every step (30 and more), which from the front is a stiff "
           "sideways sway however right its timing is. For a walk or a stand: a dance's arms sweep on purpose. Value: "
           "the larger range; detail: each forearm's least and greatest angle and the frames they are at.")
    args = {"cast": "cast member (or armature)"}
    default_max = 20.0

    def needs(self, args, ctx, need):
        arm, _ = ctx.cast(args)
        need.bone(arm, "upper_body", "?upper_body2", "elbow.L", "wrist.L", "elbow.R", "wrist.R")
        return {"arm": arm}

    def compute(self, args, ctx, data, frames, st):
        arm = st["arm"]
        W, rest, _ = data.bones(arm, ["upper_body2" if data.has(arm, "?upper_body2") else "upper_body"], frames)
        left = (geom.unscaled(W[:, 0])[:, :3, :3] @ geom.unscaled(rest[0])[:3, :3].T)[:, :, 0]   # the chest's left
        f = np.asarray(frames)
        worst, detail = 0.0, {"at_frame": None}
        for s, out in (("L", 1.0), ("R", -1.0)):
            J = data.bones(arm, [f"elbow.{s}", f"wrist.{s}"], frames)[0][:, :, :3, 3]
            fore = J[:, 1] - J[:, 0]
            side = out * np.sum(fore * left, 1) / np.maximum(np.linalg.norm(fore, axis=1), 1e-9)
            deg = np.degrees(np.arcsin(np.clip(side, -1.0, 1.0)))
            lo, hi = int(np.argmin(deg)), int(np.argmax(deg))
            detail[f"forearm.{s}"] = {"in_deg": round(float(deg[lo]), 1), "out_deg": round(float(deg[hi]), 1),
                                      "frames": [int(f[lo]), int(f[hi])]}
            if float(deg[hi] - deg[lo]) > worst:
                worst, detail["at_frame"] = float(deg[hi] - deg[lo]), int(f[lo])
        return worst, detail
