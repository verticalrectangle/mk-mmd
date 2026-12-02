"""Hair where it must not be: strands_over (docs/design.md: Checks). Chains of a cast member's families measured on the
baked bones (what renders, as `penetration` measures them), seen from the shot's camera: a chain point in front of a
target, on the frames the member shows."""
import numpy as np

from ..core import cast as CN
from ..core import transition as TR
from ..solvers import geom
from . import CheckError, Metric, metric
from .camera import project
from .order import runs

FACE = {"across": 0.75, "up": 0.45, "down": 1.5}    # the face's region in eye distances from between the eyes
FACING = 0.17                                       # a face turned further from the camera than 80 degrees shows none


def _list(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def cut_shots(project, frames):
    """The cut's shot on each of `frames` (the shot table's entries without `plate`: the last that starts at or before a
    frame, the first before the first), or None without a shot table."""
    starts = sorted((TR.frame_of(s.get("from", 0.0), project.fps, project.frame0), s["name"])
                    for s in project.data.get("shot") or [] if not s.get("plate"))
    if not starts:
        return [None] * len(frames)
    at = np.array([f for f, _ in starts])
    return [starts[max(int(np.searchsorted(at, f, side="right")) - 1, 0)][1] for f in frames]


def shown(project, member, frames):
    """(F,) bool: the frames `member` renders on ([[cast]] `shows`, as the build hides it outside its spans)."""
    try:
        spans = CN.shows(member)
    except ValueError as e:
        raise CheckError(f"strands_over: cast {member.get('name')!r}: {e}") from None
    if spans is None:
        return np.ones(len(frames), bool)
    on = [(TR.frame_of(a, project.fps, project.frame0), TR.frame_of(b, project.fps, project.frame0)) for a, b in spans]
    return np.array([any(a <= f < b for a, b in on) for f in frames], bool)


def box_front(c, X, C, R, half):
    """How far (m) each point X (n, 3) lies in front of the boxes (centres C (m, 3), axes R (m, 3, 3) as columns, half
    sizes (m, 3)) seen from `c` (3,): along the ray from c through the point, from the point to where the ray enters a
    box beyond it, the nearest such box; NaN where no box lies behind the point (a point inside a box is not in front)."""
    lc = np.einsum("mj,mjk->mk", c[None] - C, R)                             # the camera in each box's frame
    lx = np.einsum("nj,mjk->mnk", X, R) - np.einsum("mj,mjk->mk", C, R)[:, None]
    d = lx - lc[:, None]                                                     # the ray to each point: t = 1 at the point
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half[:, None] - lc[:, None]) / d
        t2 = (half[:, None] - lc[:, None]) / d
    near = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf).max(2)
    far = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(2)
    hit = np.isfinite(near) & (near <= far) & (near > 1.0)
    dist = np.where(hit, (near - 1.0) * np.linalg.norm(d, axis=2), np.inf).min(0)
    return np.where(np.isfinite(dist), dist, np.nan)


def face_front(c, X, eye_l, eye_r, head_up, region):
    """How far (m) each point X (n, 3) lies in front of the face as the camera at `c` sees it, NaN where the point is
    not over the face's region: the face is the plane through the eyes (`eye_l`, `eye_r`: the eye bones' heads) square
    to the way the face looks (across the eyes and up the head bone, `head_up`); the region, in eye distances from
    between the eyes, `across` either way, `up` to the brow and `down` to the chin, as the point falls on it along the
    view; in front: along the view from the plane to the point. A face turned away from the camera has no front."""
    mid = (eye_l + eye_r) / 2.0
    xa = eye_l - eye_r
    w = np.linalg.norm(xa)
    xa = xa / w
    za = head_up - xa * (head_up @ xa)
    za = za / np.linalg.norm(za)
    ya = np.cross(xa, za)                                       # her forward: x her left, z up (a model faces -y)
    v = c - mid
    v = v / np.linalg.norm(v)
    if v @ ya < FACING:
        return np.full(len(X), np.nan)
    P = X - mid
    t = (P @ ya) / (v @ ya)                                     # along the view, the point's height over the plane
    Q = P - t[:, None] * v
    qx, qz = Q @ xa / w, Q @ za / w
    inside = (np.abs(qx) < region["across"]) & (qz < region["up"]) & (qz > -region["down"])
    return np.where(inside, t, np.nan)


@metric
class StrandsOver(Metric):
    name = "strands_over"
    doc = ("Hair over what it must not cover: chain points of a cast member's families in front of a target as the "
           "shot's camera sees it, on the frames the member shows, measured on the baked bones (what renders). The target "
           "is her face (`over = \"face\"`: the region between her cheeks, brow and chin, found from her eye and head "
           "bones) or a worn prop (`over = {prop = NAME}`: the prop card's collision boxes). Value: the frames with a "
           "point in front by more than `margin_mm`.")
    args = {"cast": "cast member (needs its rig.json)", "families": "chain families (required)",
            "over": "\"face\" or {prop = NAME}",
            "shots": "shot names (default: every shot of the frames)",
            "margin_mm": "how far in front a point must be to count (default 5 mm)",
            "region": "the face's region in eye distances from between the eyes: {across, up, down} (default "
                      f"{FACE['across']}, {FACE['up']}, {FACE['down']})",
            "output": "whose camera (default the project's first output)"}
    default_max = 0

    def needs(self, args, ctx, need):
        if ctx.project is None:
            raise CheckError("strands_over: needs a project (its cast and shots)")
        arm, rig = ctx.cast(args)
        if rig is None:
            raise CheckError("strands_over: needs the model's rig.json (cast with rig/asset, or rig = path)")
        fams = _list(args.get("families"))
        if not fams:
            raise CheckError("strands_over: give families")
        chains = [c for _, c in geom.split_chains(rig, fams)]
        if not chains:
            raise CheckError(f"strands_over: no chains in families {fams}")
        ch = geom.Chains(dict(rig, chains=chains), fams)
        root = {b: c["bones"][0] for c in chains for b in c["bones"]}
        need.bone(arm, *ch.bones)
        need.camera = True
        over = args.get("over")
        st = {"arm": arm, "chains": ch, "root": [root[b] for b in ch.bones],
              "member": ctx.project.cast_member(args.get("cast"))}
        if over == "face":
            need.bone(arm, "head", "eye.L", "eye.R")
            st["region"] = dict(FACE, **(args.get("region") or {}))
        elif isinstance(over, dict) and over.get("prop"):
            st["idx"] = need.collider_specs([{"type": "prop", "prop": over["prop"]}], arm)
        else:
            raise CheckError(f"strands_over: over = {over!r}: \"face\" or {{prop = NAME}}")
        outs = ctx.project.outputs
        st["output"] = args.get("output") or (outs[0].name if outs else None)
        st["size"] = ctx.project.output(st["output"]).size if st["output"] else None
        return st

    def compute(self, args, ctx, data, frames, st):
        proj, ch = ctx.project, st["chains"]
        shots = cut_shots(proj, frames)
        want = set(_list(args.get("shots")))
        keep = shown(proj, st["member"], frames) & np.array([not want or s in want for s in shots], bool)
        fs = [f for f, k in zip(frames, keep) if k]
        if not fs:
            raise CheckError(f"strands_over: cast {st['member'].get('name')!r} shows on none of the frames asked "
                             f"{'in ' + str(sorted(want)) if want else ''}")
        names = [s for s, k in zip(shots, keep) if k]
        margin = float(args.get("margin_mm", 5.0)) / 1000.0
        X0, own, _ = ch.points()
        W, rest, _ = data.bones(st["arm"], ch.bones, fs)
        D = W @ np.linalg.inv(rest)[None]
        cam = data.camera(fs, output=st["output"])
        size = st["size"] or tuple(cam["resolution"])
        if "region" in st:
            H, _, _ = data.bones(st["arm"], ["head", "eye.L", "eye.R"], fs)
        else:
            shapes = geom.Shapes()
            for it in data.colliders(st["idx"]):
                shapes.add_item(dict(it))
            P = shapes.pack()
            if not P["box"]["n"]:
                raise CheckError(f"strands_over: prop {args['over']['prop']!r} has no collision boxes")
            Rs, ps, _, _ = data.source_frames(shapes.sources, fs)
        by_shot, total, worst = {}, 0, (0.0, None)
        for k, f in enumerate(fs):
            X = geom.apply(D[k][own], X0)
            uv, depth = project(X, cam, k, size)
            seen = (depth > 0) & (uv >= 0).all(1) & (uv <= 1).all(1)
            c = cam["world"][k][:3, 3]
            if "region" in st:
                front = face_front(c, X, H[k, 1, :3, 3], H[k, 2, :3, 3], H[k, 0, :3, 1], st["region"])
            else:
                C, R, half, _ = geom.world(P, Rs[k], ps[k])["box"]
                front = box_front(c, X, C, R, half)
            hit = seen & (np.nan_to_num(front, nan=-1.0) > margin)
            if not hit.any():
                continue
            total += 1
            row = by_shot.setdefault(names[k], {"frames": [], "chains": {}, "bones": {}, "max_mm": 0.0, "at_frame": f})
            row["frames"].append(f)
            mm = float(np.nanmax(np.where(hit, front, np.nan))) * 1000.0
            if mm > row["max_mm"]:
                row["max_mm"], row["at_frame"] = mm, f
            if mm > worst[0]:
                worst = (mm, f)
            on = np.nonzero(hit)[0]
            for r in sorted({st["root"][own[i]] for i in on}):
                row["chains"][r] = row["chains"].get(r, 0) + 1
            for b in sorted({ch.bones[own[i]] for i in on}):
                row["bones"][b] = row["bones"].get(b, 0) + 1
        lines = []
        for s, row in by_shot.items():
            row["max_mm"] = round(row["max_mm"], 1)
            row["n"] = len(row["frames"])
            row["frames"] = runs(row["frames"])
            row["chains"] = dict(sorted(row["chains"].items(), key=lambda kv: -kv[1]))
            row["bones"] = dict(sorted(row["bones"].items(), key=lambda kv: -kv[1])[:8])
            lines.append(f"{s}: {row['n']} frames ({row['frames']}), up to {row['max_mm']:.0f} mm in front at "
                         f"{row['at_frame']}: " + ", ".join(f"{r} {n}" for r, n in row["chains"].items())
                         + " (bones " + ", ".join(f"{b} {n}" for b, n in row["bones"].items()) + ")")
        detail = {"by_shot": by_shot, "lines": lines, "frames_measured": len(fs)}
        if worst[1] is not None:
            detail["at_frame"] = worst[1]
        return float(total), detail
