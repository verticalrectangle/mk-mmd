"""The order a cut-out look lays its pieces in: order_flips (docs/design.md: Checks).

A vector look cut out of paper lays its pieces far to near by each piece's median depth less its `nearer`
(mkmmd.core.cutout, mkr/mkr/src/cutout.rs): two pieces within millimetres of each other are a coin toss on every step,
and a piece laid after another grows over it. mkr keeps the order it laid each finished picture's pieces in beside the
frames (mkmmd.render.mkr.keep_order); this reads it."""
import fnmatch

import numpy as np

from ..render import mkr as MKR
from . import CheckError, Metric, metric

SCALE = 2                     # the pieces' pixels are counted in the passes, at twice the frame's size


def _list(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def runs(frames):
    """Sorted frames as runs: "361-370, 375, 380-392"."""
    out, run = [], None
    for f in frames:
        if run is not None and f == run[1] + 1:
            run[1] = f
            continue
        if run is not None:
            out.append(run)
        run = [f, f]
    if run is not None:
        out.append(run)
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


def label(materials):
    """A piece's name in reports: its materials (a group of many: the first two and how many more)."""
    return "+".join(materials) if len(materials) <= 3 else "+".join(materials[:2]) + f"+{len(materials) - 2} more"


def matches(pairs, a, b):
    """Whether the pair of pieces (their material lists) is one of `pairs` ([pattern, pattern], either way round)."""
    def hit(p, mats):
        return any(fnmatch.fnmatchcase(m, p) for m in mats) or fnmatch.fnmatchcase("+".join(mats), p)
    return any((hit(p, a) and hit(q, b)) or (hit(p, b) and hit(q, a)) for p, q in pairs)


def judged(st, a, b):
    """Whether the check judges the pair: one of its `pairs` (all when none) and not one it ignores."""
    return (not st["pairs"] or matches(st["pairs"], a, b)) and not matches(st["ignore"], a, b)


def series_of(doc, frames, shots):
    """{(layer, shot): [(frame, record)] by frame}: the records of `doc` (mkr.load_order) on `frames` in `shots` (all
    when empty); a layer is the folder a picture is in ("frame" for the cut's own, "plate/<shot>", ...)."""
    fs, out = set(frames), {}
    for path, r in doc["files"].items():
        if int(r["frame"]) not in fs or (shots and r["shot"] not in shots):
            continue
        layer = path.rsplit("/", 1)[0] if "/" in path else "frame"
        out.setdefault((layer, r["shot"]), []).append((int(r["frame"]), r))
    return {k: sorted(v, key=lambda fr: fr[0]) for k, v in out.items()}


def pairs_of(doc, recs, min_px, cover):
    """The pairs of pieces of one series (`recs`: [(frame, record)]) one of which lies on the other on some frame (the
    boxes' intersection at least `cover` of the smaller box), both at least `min_px` frame pixels: (frames (F,), names
    [materials per piece], A, B (pair indices), valid (F, n): both there, one on the other, under (F, n): A laid before
    B, gap (F, n): A's key less B's, mm)."""
    ids, names, rows = {}, [], []
    for f, r in recs:
        groups = doc["pieces"].get(r["pieces"])
        if groups is None:
            raise CheckError(f"order_flips: frame {f}: its pieces' table {r['pieces']!r} is not in the order file")
        row = []
        for k, (g, median, nearer, count, box) in enumerate(r["order"]):
            if box is None or count < min_px * SCALE * SCALE:
                continue
            mats = groups.get(str(g)) or [f"group {g}"]
            key = "\n".join(mats)
            if key not in ids:
                ids[key] = len(names)
                names.append(mats)
            row.append((ids[key], k, float(median) - float(nearer), box))
        rows.append(row)
    F, P = len(recs), len(names)
    key = np.full((F, P), np.nan)
    rank = np.full((F, P), -1)
    box = np.zeros((F, P, 4))
    for i, row in enumerate(rows):
        for p, k, v, b in row:
            key[i, p], rank[i, p], box[i, p] = v, k, b
    there = rank >= 0
    A, B = np.triu_indices(P, 1)
    ba, bb = box[:, A], box[:, B]
    w = np.minimum(ba[..., 2], bb[..., 2]) - np.maximum(ba[..., 0], bb[..., 0]) + 1
    h = np.minimum(ba[..., 3], bb[..., 3]) - np.maximum(ba[..., 1], bb[..., 1]) + 1
    area = (box[..., 2] - box[..., 0] + 1) * (box[..., 3] - box[..., 1] + 1)
    small = np.minimum(area[:, A], area[:, B])
    valid = there[:, A] & there[:, B] & (w > 0) & (h > 0) & (np.clip(w, 0, None) * np.clip(h, 0, None) >= cover * small)
    keep = valid.any(0)
    A, B, valid = A[keep], B[keep], valid[:, keep]
    under = rank[:, A] < rank[:, B]
    gap = (key[:, A] - key[:, B]) * 1000.0
    return np.array([f for f, _ in recs]), names, A, B, valid, under, gap


def _span(v):
    return [round(float(v.min()), 2), round(float(v.max()), 2)]


@metric
class OrderFlips(Metric):
    name = "order_flips"
    doc = ("How a cut-out look lays its pieces, as mkr laid them in the frames on disk (its order file beside them): per "
           "shot and layer, every pair of pieces one of which lies on the other on the screen (their boxes' intersection "
           "`cover` of the smaller box) and whose order changes between two frames of the shot while on one side of the "
           "change their keys never lie more than `toss_mm` apart (a flip: a coin toss, or a median that walks past "
           "another's as the view turns; a piece laid after another grows over it, so a flip shows as parts that come "
           "and go; pieces that pass each other by more both ways, a hand before the body, are `crossings`), and every "
           "pair that keeps its order with less than `margin_mm` between their keys on some frame (at risk). Value: the "
           "pairs that flip.")
    args = {"shots": "shot names (default: every shot the frames are in)",
            "toss_mm": "a pair whose order changes is a flip when on one side of the change its keys stay this close "
                       "(default 5 mm)",
            "margin_mm": "a pair that never flips is at risk on frames its keys are closer than this (default 2 mm)",
            "cover": "a pair is judged on frames its boxes' intersection covers this share of the smaller box "
                     "(default 0.5)",
            "min_px": "leave out pieces smaller than this on a frame (frame pixels, default 40)",
            "ignore": "pairs of pieces whose order changes by design: [[pattern, pattern], ...] (fnmatch on their "
                      "materials' names, either way round)",
            "pairs": "judge only these pairs of pieces (as `ignore`; default every pair)",
            "output": "the output whose frames are read (default the project's first)",
            "preset": "the render preset whose frames are read (default final)",
            "worst": "how many flips and pairs at risk the detail lists (default 20)"}
    sampled = False
    default_max = 0

    def needs(self, args, ctx, need):
        if ctx.project is None:
            raise CheckError("order_flips: needs a project (the rendered frames' order file)")
        outs = ctx.project.outputs
        out = args.get("output") or (outs[0].name if outs else None)
        if out is None:
            raise CheckError("order_flips: the project has no [[output]]")
        st = {"dir": ctx.project.root / "renders" / args.get("preset", "final") / out}
        for k in ("ignore", "pairs"):
            st[k] = [list(p) for p in args.get(k) or []]
            if any(len(p) != 2 for p in st[k]):
                raise CheckError(f"order_flips: {k} = {args.get(k)!r}: pairs of patterns [[a, b], ...]")
        return st

    def compute(self, args, ctx, data, frames, st):
        doc = MKR.load_order(st["dir"])
        if not doc["files"]:
            raise CheckError(f"order_flips: {st['dir']} has no {MKR.ORDER}: render the frames with mkr (mk render "
                             f"--engine mkr) to have it kept")
        shots = set(_list(args.get("shots")))
        series = series_of(doc, frames, shots)
        if not series:
            raise CheckError(f"order_flips: no frame of {sorted(shots) or 'the frames asked'} has its pieces' order in "
                             f"{st['dir'] / MKR.ORDER}")
        margin = float(args.get("margin_mm", 2.0))
        toss = float(args.get("toss_mm", 5.0))
        min_px = float(args.get("min_px", 40))
        cover = float(args.get("cover", 0.5))
        flips, risks, by_shot = [], [], {}
        for (layer, shot), recs in sorted(series.items(), key=lambda kv: kv[1][0][0]):
            fr, names, A, B, valid, under, gap = pairs_of(doc, recs, min_px, cover)
            where = shot if layer == "frame" else f"{shot} ({layer})"
            n_under, n_over = (valid & under).sum(0), (valid & ~under).sum(0)
            flipped = (n_under > 0) & (n_over > 0)
            row = {"frames": len(recs), "flips": 0, "crossings": 0, "at_risk": 0}
            for j in np.nonzero(flipped)[0]:
                a, b = names[A[j]], names[B[j]]
                if not judged(st, a, b):
                    continue
                v = valid[:, j]
                state = under[v, j]
                changes = int((state[1:] != state[:-1]).sum())
                u, o = v & under[:, j], v & ~under[:, j]
                gu, go = gap[u, j], gap[o, j]
                worst = min(np.abs(gu).max(), np.abs(go).max())
                if worst > toss:
                    row["crossings"] += 1
                    continue
                minor = u if u.sum() <= o.sum() else o
                flips.append({"shot": shot, "layer": layer, "a": label(a), "b": label(b), "changes": changes,
                              "a_under_b": runs(fr[u].tolist()), "a_over_b": runs(fr[o].tolist()),
                              "gap_mm": {"a_under_b": _span(gu), "a_over_b": _span(go)},
                              "at_frame": int(fr[minor][0]), "_rank": (-changes, float(worst)),
                              "line": f"{where}: {label(a)} | {label(b)}: under on {runs(fr[u].tolist())} (gap "
                                      f"{_span(gu)[0]:+.2f}..{_span(gu)[1]:+.2f} mm), over on {runs(fr[o].tolist())} "
                                      f"({_span(go)[0]:+.2f}..{_span(go)[1]:+.2f} mm), {changes} changes"})
                row["flips"] += 1
            close = valid & (np.abs(gap) < margin)
            for j in np.nonzero(~flipped & close.any(0))[0]:
                a, b = names[A[j]], names[B[j]]
                if not judged(st, a, b):
                    continue
                c = close[:, j]
                g = np.abs(gap[valid[:, j], j])
                k = int(np.argmin(np.where(valid[:, j], np.abs(gap[:, j]), np.inf)))
                side = "under" if under[k, j] else "over"
                risks.append({"shot": shot, "layer": layer, "a": label(a), "b": label(b), "side": side,
                              "min_gap_mm": round(float(g.min()), 3), "frames": runs(fr[c].tolist()),
                              "at_frame": int(fr[k]), "_rank": float(g.min()),
                              "line": f"{where}: {label(a)} {side} {label(b)} always, by {g.min():.2f} mm at least "
                                      f"(under {margin:g} mm on {runs(fr[c].tolist())})"})
                row["at_risk"] += 1
            by_shot[where] = row
        flips.sort(key=lambda r: r["_rank"])
        risks.sort(key=lambda r: r["_rank"])
        n = int(args.get("worst", 20))
        for r in flips + risks:
            del r["_rank"]
        detail = {"by_shot": by_shot, "flips": flips[:n], "at_risk": risks[:n], "at_risk_pairs": len(risks),
                  "lines": [r["line"] for r in flips[:n]] + [r["line"] for r in risks[:n]]}
        if flips:
            detail["at_frame"] = flips[0]["at_frame"]
        elif risks:
            detail["at_frame"] = risks[0]["at_frame"]
        return float(len(flips)), detail
