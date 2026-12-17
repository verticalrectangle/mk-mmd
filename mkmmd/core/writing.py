"""Writing: the maths of a hand that writes or draws with a held pen (docs/design.md: Grips, A writing hand).

A pen hand (`grip = "<pen>:<grip>"`) with `strokes` draws marks on a surface of a prop (`use.surface`: a page): each
mark is a path in the surface's own coordinates (metres from its centre, `u` along its right, `v` along its `up`) with
the times the tip goes down on its first point and comes off its last. Between marks the tip lifts `lift` metres off
the surface and travels to the next mark's start; before the first mark it waits lifted over it, after the last it
lifts off. A mark with its own `lift` is a move in the air (where the hand goes when it stops writing). The surface may
move: the marks ride the prop's root, frame by frame.

The hand is split as a hand writes: the forearm and the heel of the hand carry the work (the nib's path low-passed over
`follow` seconds, never more than `reach` from the nib), and the wrist and fingers make the small strokes (the pen
frame turned about the wrist joint so the nib lands on its point; the heel slides by what that turn cannot cover).
numpy only (Blender 4.2's numpy 1.24); the pose stage (mkmmd.blender.build.pose) samples the surface and keys the arm."""
import math

import numpy as np

KEYS = ("on", "marks", "lift", "follow", "reach")
MARK_KEYS = ("t", "path", "lift")
LIFT = 0.004           # m: the tip off the paper between marks
FOLLOW = 0.35          # s: the forearm's lag behind the nib (the low-pass's sigma)
REACH = 0.02           # m: how far the wrist and fingers carry the nib from where the forearm has put the hand
LAND = 0.06            # s: the tip comes off (or down) over this at the ends of the first and last marks
STEADY_INSET = 0.035   # m: the steadying hand's palm inside the surface's far corner


class WriteError(ValueError):
    pass


def parse(spec, where="strokes"):
    """A `strokes` table checked and normalised: {on, lift, follow, reach, marks: [(t0, t1, (n, 2) path, lift)]} in
    time order. Raises WriteError naming what is wrong."""
    if not isinstance(spec, dict):
        raise WriteError(f"{where}: a table {{on, marks, lift, follow, reach}}")
    bad = sorted(set(spec) - set(KEYS))
    if bad:
        raise WriteError(f"{where}: unknown key {bad[0]!r} (have {', '.join(KEYS)})")
    on = spec.get("on")
    if not isinstance(on, str) or ":" not in on:
        raise WriteError(f"{where}: `on` names the surface the marks are on, \"<prop>:<use.surface>\"")
    marks = []
    for i, m in enumerate(spec.get("marks") or []):
        w = f"{where}.marks[{i}]"
        bad = sorted(set(m) - set(MARK_KEYS))
        if bad:
            raise WriteError(f"{w}: unknown key {bad[0]!r} (have {', '.join(MARK_KEYS)})")
        t = m.get("t")
        if not (isinstance(t, (list, tuple)) and len(t) == 2):
            raise WriteError(f"{w}: `t` is [down, up]: clip seconds the tip goes down and comes off")
        t0, t1 = float(t[0]), float(t[1])
        if t1 < t0:
            raise WriteError(f"{w}: comes off at {t1:g} s before it goes down at {t0:g} s")
        path = np.asarray(m.get("path") or [], float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) == 0 or not np.isfinite(path).all():
            raise WriteError(f"{w}: `path` is [[u, v], ...]: metres on the surface from its centre")
        if marks and t0 < marks[-1][1] - 1e-9:
            raise WriteError(f"{w}: goes down at {t0:g} s, before the mark before it comes off ({marks[-1][1]:g} s)")
        lift = float(m.get("lift", 0.0))
        if lift < 0:
            raise WriteError(f"{w}: `lift` is metres above the surface, not {lift:g}")
        marks.append((t0, t1, path, lift))
    if not marks:
        raise WriteError(f"{where}: `marks` is empty: give at least one [{{t = [down, up], path = [[u, v], ...]}}]")
    out = {"on": on, "marks": marks}
    for k, d in (("lift", LIFT), ("follow", FOLLOW), ("reach", REACH)):
        v = float(spec.get(k, d))
        if v < 0:
            raise WriteError(f"{where}: `{k}` is not negative ({v:g})")
        out[k] = v
    return out


def surface_axes(entry):
    """(center, x, y, n) of a card's `use.surface` entry in the prop's frame: `x` its right (up cross normal), `y` its
    up, `n` its normal, all unit."""
    n = np.asarray(entry.get("normal", (0.0, 0.0, 1.0)), float)
    n = n / np.linalg.norm(n)
    y = np.asarray(entry.get("up", (0.0, 1.0, 0.0)), float)
    y = y - (y @ n) * n
    y = y / np.linalg.norm(y)
    return np.asarray(entry["center"], float), np.cross(y, n), y, n


def off_surface(spec, size, tol=1e-4):
    """(mark index, [u, v]) of the first point of a drawn mark (no `lift`) outside a surface of `size` [w, h], or None."""
    hw, hh = 0.5 * float(size[0]) + tol, 0.5 * float(size[1]) + tol
    for i, (_, _, path, lift) in enumerate(spec["marks"]):
        if lift:
            continue
        out = (np.abs(path[:, 0]) > hw) | (np.abs(path[:, 1]) > hh)
        if out.any():
            return i, path[int(np.argmax(out))].tolist()
    return None


def _along(path, s):
    """The point a share `s` (0..1) of the way along a polyline, by length."""
    if len(path) == 1:
        return path[0]
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return path[0]
    d = min(max(s, 0.0), 1.0) * total
    cum = np.r_[0.0, np.cumsum(seg)]
    k = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
    f = (d - cum[k]) / seg[k] if seg[k] > 0 else 0.0
    return path[k] + f * (path[k + 1] - path[k])


def _ease(s):
    """A stroke's pace: half even, half eased at both ends (a pencil starts and stops a line a little slower)."""
    return s - 0.5 * math.sin(2 * math.pi * s) / (2 * math.pi)


def _smooth(s):
    return s * s * (3 - 2 * s)


def tip_uvh(spec, times):
    """(n, 3) the tip at clip seconds `times`: [u, v, h], h metres above the surface."""
    marks, lift = spec["marks"], spec["lift"]
    out = np.zeros((len(times), 3))
    for k, t in enumerate(np.asarray(times, float)):
        i = int(np.searchsorted([m[0] for m in marks], t, side="right")) - 1
        if i < 0:                                       # waiting over the first mark, coming down at its start
            t0, _, path, h = marks[0]
            s = min(max((t0 - t) / LAND, 0.0), 1.0)
            out[k] = [*path[0], h + max(lift, h) * _smooth(s) if not h else h]
            continue
        t0, t1, path, h = marks[i]
        if t <= t1:                                     # on the mark
            s = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            out[k] = [*_along(path, _ease(s)), h]
            continue
        if i + 1 == len(marks):                         # off the last mark
            s = min((t - t1) / LAND, 1.0)
            out[k] = [*path[-1], h + (0.0 if h else lift * _smooth(s))]
            continue
        n0, _, npath, nh = marks[i + 1]                 # in the air from this mark's end to the next one's start
        s = (t - t1) / (n0 - t1)
        a, b = path[-1], npath[0]
        e = _smooth(s)
        top = max(lift, h, nh)
        bump = math.sqrt(max(math.sin(math.pi * s), 0.0))   # up quickly, over, down quickly
        base = h + (nh - h) * e
        out[k] = [*(a + (b - a) * e), base + (top - base) * bump if (h == 0 or nh == 0) else base]
    return out


def to_world(uvh, entry, roots):
    """(n, 3) world points of surface points `uvh` ((n, 3)) on a prop whose root's world matrix is `roots` ((n, 4, 4),
    one per point: the surface moves with the prop)."""
    c, x, y, nrm = surface_axes(entry)
    local = c[None] + uvh[:, :1] * x[None] + uvh[:, 1:2] * y[None] + uvh[:, 2:3] * nrm[None]
    roots = np.asarray(roots, float)
    return np.einsum("nij,nj->ni", roots[:, :3, :3], local) + roots[:, :3, 3]


def _gauss(x, sigma):
    """`x` ((n, k)) low-passed along its first axis by a Gaussian of `sigma` samples, the ends held."""
    if sigma <= 0 or len(x) < 2:
        return np.array(x, float)
    r = int(math.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, j], w, mode="valid") for j in range(x.shape[1])], 1)


def heel_path(nib, fps, follow=FOLLOW, reach=REACH):
    """(n, 3) where the forearm puts the hand (its nib point) on each frame: the nib's path low-passed over `follow`
    seconds and pulled toward the nib wherever it would be more than `reach` from it."""
    nib = np.asarray(nib, float)
    base = _gauss(nib, follow * float(fps))
    d = nib - base
    dist = np.linalg.norm(d, axis=1)
    over = dist > reach
    if reach > 0:
        base[over] = nib[over] - d[over] * (reach / dist[over])[:, None]
    else:
        base = nib.copy()
    return base


def _turn(a, b):
    """3x3 rotation turning the direction of `a` onto the direction of `b` the least way."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:
        raise WriteError("the wrist would turn the pen right round")
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def pen_frames(nib, base, R, target_in_wrist):
    """(n, 4, 4) pen frames (origin the nib, axes the pen's) of a hand whose forearm puts the nib at `base` with the
    pen at the writing rotations `R` ((n, 3, 3)) and whose wrist turns the pen so the nib lands on `nib`: the turn is
    about the wrist joint (its head, `inv(target_in_wrist)` in the pen frame), the least turn that points the hand at
    the nib's point; what the turn cannot cover (nearer or farther from the wrist) the heel slides."""
    w = np.linalg.inv(np.asarray(target_in_wrist, float))[:3, 3]
    nib, base, R = np.asarray(nib, float), np.asarray(base, float), np.asarray(R, float)
    G = np.tile(np.eye(4), (len(nib), 1, 1))
    for k in range(len(nib)):
        pivot = base[k] + R[k] @ w
        Q = _turn(base[k] - pivot, nib[k] - pivot) if np.linalg.norm(nib[k] - base[k]) > 1e-7 else np.eye(3)
        G[k, :3, :3] = Q @ R[k]
        G[k, :3, 3] = nib[k]
    return G


def first_miss(wrists, shoulder, length, share=0.97):
    """(index, distance) of the first wrist farther from the shoulder than `share` of the arm's `length`, or None."""
    d = np.linalg.norm(np.asarray(wrists, float) - np.asarray(shoulder, float)[None], axis=1)
    over = np.nonzero(d > share * float(length))[0]
    return (int(over[0]), float(d[over[0]])) if len(over) else None


def mark_at(spec, t):
    """The index of the mark the tip is on or heading for at clip second `t` (the last one after them)."""
    starts = [m[0] for m in spec["marks"]]
    i = int(np.searchsorted(starts, t, side="right")) - 1
    if i < 0:
        return 0
    return i if t <= spec["marks"][i][1] or i + 1 == len(starts) else i + 1


def steady_place(entry, side, inset=STEADY_INSET, lift=0.012, at=None):
    """(point, dir, palm) in the prop's frame of a hand lying flat on a surface's far corner on its own side (`side`
    "L" or "R": the character's left lies on the surface's left), holding it down: the palm centre `inset` inside both
    edges (or at the surface point `at` = [u, v]: a short arm holds the page nearer) and `lift` over the paper (the
    wrist joint over the palm's heel), the fingers toward the far edge and a little in, the palm on the surface."""
    c, x, y, n = surface_axes(entry)
    w, h = (float(v) for v in entry["size"])
    sx = -1.0 if side == "L" else 1.0
    if at is not None:
        corner = c + float(at[0]) * x + float(at[1]) * y
    else:
        corner = c + sx * (0.5 * w - inset) * x + (0.5 * h - inset) * y
    d = y - 0.35 * sx * x
    d = d / np.linalg.norm(d)
    return corner - 0.06 * d + lift * n, d, -n
