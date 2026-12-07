"""Line capitals (docs/design.md: Text, Line capitals), bpy-free, numpy only: thin capitals drawn as single strokes of
even width, set in widely spaced rows with a ruled line under each, written in the wake of a moving pen (a toe, a hand,
a ribbon's tip) so that every word is whole on its own moment.

The alphabet is the library's own: geometric capitals of one line each, on a cap height of 1 (x right, y up, the
baseline at y = 0), every letter a few polylines (arcs sampled every 6 degrees). A row is set from its words (any
case; letters outside the alphabet are refused), each word its letters `track` caps apart and the words `space` caps
apart. A pass is the pen going along a row from `x0` to `x1` between two clip seconds: the wake is a front that runs
with it, and a stroke is laid where the front has been, so each stroke is split into pieces that run the same way as
the front (x never going back), every piece with the two clip seconds the front crosses its ends (a piece upright to
the front, a stem of an I, is laid over the `least` seconds up to the front's reaching it, so that a word is whole on
the pass's last moment). Nothing here knows what the words say: callers pass them from
the timeline and never print them."""
import math

import numpy as np

STEP = 6.0                   # degrees between sampled points on an arc


class LineCapsError(ValueError):
    """A row or a pass that cannot be set."""


def _arc(cx, cy, rx, ry, a0, a1):
    n = max(2, int(math.ceil(abs(a1 - a0) / STEP)) + 1)
    a = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * math.cos(v), cy + ry * math.sin(v)) for v in a]


def _glyphs():
    """{letter: (advance width in caps, [polyline, ...])}: each polyline a list of (x, y) in pen order."""
    R = 0.43                                              # a round letter's half width
    g = {
        "A": (0.68, [[(0, 0), (0.34, 1), (0.68, 0)], [(0.13, 0.38), (0.55, 0.38)]]),
        "B": (0.56, [[(0, 0), (0, 1), (0.3, 1), *_arc(0.3, 0.755, 0.245, 0.245, 90, -90), (0, 0.51)],
                     [(0, 0.51), (0.32, 0.51), *_arc(0.32, 0.255, 0.255, 0.255, 90, -90), (0, 0)]]),
        "C": (0.8, [_arc(R, 0.5, R, 0.5, 42, 318)]),
        "D": (0.72, [[(0, 0), (0, 1), (0.24, 1), *_arc(0.24, 0.5, 0.48, 0.5, 90, -90), (0, 0)]]),
        "E": (0.54, [[(0.54, 1), (0, 1), (0, 0), (0.54, 0)], [(0, 0.5), (0.44, 0.5)]]),
        "F": (0.54, [[(0.54, 1), (0, 1), (0, 0)], [(0, 0.5), (0.44, 0.5)]]),
        "G": (0.86, [[*_arc(R, 0.5, R, 0.5, 42, 360), (0.5, 0.5)]]),
        "H": (0.64, [[(0, 0), (0, 1)], [(0.64, 0), (0.64, 1)], [(0, 0.5), (0.64, 0.5)]]),
        "I": (0.0, [[(0, 0), (0, 1)]]),
        "J": (0.44, [[(0.44, 1), *_arc(0.22, 0.24, 0.22, 0.24, 0, -180)]]),
        "K": (0.6, [[(0, 0), (0, 1)], [(0.6, 1), (0, 0.4)], [(0.2, 0.6), (0.62, 0)]]),
        "L": (0.5, [[(0, 1), (0, 0), (0.5, 0)]]),
        "M": (0.8, [[(0, 0), (0, 1), (0.4, 0.18), (0.8, 1), (0.8, 0)]]),
        "N": (0.66, [[(0, 0), (0, 1), (0.66, 0), (0.66, 1)]]),
        "O": (0.86, [_arc(R, 0.5, R, 0.5, 90, 450)]),
        "P": (0.56, [[(0, 0), (0, 1), (0.3, 1), *_arc(0.3, 0.74, 0.26, 0.26, 90, -90), (0, 0.48)]]),
        "Q": (0.86, [_arc(R, 0.5, R, 0.5, 90, 450), [(0.54, 0.26), (0.88, -0.06)]]),
        "R": (0.6, [[(0, 0), (0, 1), (0.3, 1), *_arc(0.3, 0.74, 0.26, 0.26, 90, -90), (0, 0.48)],
                    [(0.24, 0.48), (0.6, 0)]]),
        "S": (0.58, [[*_arc(0.29, 0.75, 0.27, 0.25, 30, 270), *_arc(0.29, 0.25, 0.29, 0.25, 90, -150)]]),
        "T": (0.62, [[(0, 1), (0.62, 1)], [(0.31, 1), (0.31, 0)]]),
        "U": (0.62, [[(0, 1), *_arc(0.31, 0.31, 0.31, 0.31, 180, 360), (0.62, 1)]]),
        "V": (0.66, [[(0, 1), (0.33, 0), (0.66, 1)]]),
        "W": (0.94, [[(0, 1), (0.22, 0), (0.47, 0.78), (0.72, 0), (0.94, 1)]]),
        "X": (0.62, [[(0, 0), (0.62, 1)], [(0, 1), (0.62, 0)]]),
        "Y": (0.64, [[(0, 1), (0.32, 0.5), (0.64, 1)], [(0.32, 0.5), (0.32, 0)]]),
        "Z": (0.6, [[(0, 1), (0.6, 1), (0, 0), (0.6, 0)]]),
    }
    return {k: (w, [np.asarray(s, np.float64) for s in strokes]) for k, (w, strokes) in g.items()}


GLYPHS = _glyphs()


def setrow(words, track=0.42, space=0.75, condense=1.0):
    """A row set at a cap height of 1: (words, width), words a list of {x0, x1, strokes} (x0..x1 the word's ink, caps
    from the row's left end; strokes the polylines, (n, 2), in caps on the row's baseline). `condense` narrows every
    letter by that factor (a tall frame's row set large), the spacing staying as given."""
    out, x = [], 0.0
    k = np.array([condense, 1.0])
    for i, word in enumerate(words):
        if i:
            x += space
        x0, strokes = x, []
        for j, ch in enumerate(word.upper()):
            if ch not in GLYPHS:
                raise LineCapsError(f"word {i + 1}: letter {j + 1} is not in the alphabet (A to Z)")
            if j:
                x += track
            w, polys = GLYPHS[ch]
            strokes += [p * k + (x, 0.0) for p in polys]
            x += w * condense
        out.append({"x0": x0, "x1": x, "strokes": strokes})
    return out, x


def wake(strokes, x0, x1, t0, t1, least=1.0 / 60):
    """The pieces of `strokes` (caps or metres, x along the pass) laid by a front running linearly from x = `x0` at clip
    second `t0` to `x1` at `t1` (x1 < x0: a pass to the left): [{"p": (n, 2), "t": (n,)}], each piece's points in the
    front's order, the clip second each point is laid (the front's time at its x, a run upright to the front spread
    over the `least` s before the front reaches it, never before the pass starts), never decreasing along the piece."""
    if t1 <= t0 or x1 == x0:
        raise LineCapsError("a pass needs t1 > t0 and two different ends")
    d = 1.0 if x1 > x0 else -1.0
    speed = (x1 - x0) / (t1 - t0)

    def front(x):
        return t0 + (x - x0) / speed

    pieces = []
    for s in strokes:
        s = np.asarray(s, np.float64)
        u = d * s[:, 0]
        cuts, run = [0], 0.0
        for k in range(1, len(s)):            # split where the stroke turns back against the front
            du = u[k] - u[k - 1]
            if abs(du) < 1e-9:
                continue
            sign = 1.0 if du > 0 else -1.0
            if run and sign != run:
                cuts.append(k - 1)
            run = sign
        cuts.append(len(s) - 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            p = s[a:b + 1]
            if d * (p[-1, 0] - p[0, 0]) < 0:
                p = p[::-1]
            t = np.array([front(x) for x in p[:, 0]])
            length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            if length[-1] > 0 and np.ptp(t) < least:   # a run upright to the front: drawn along its length as it comes
                t = np.maximum(t - least * (1.0 - length / length[-1]), t0)
            pieces.append({"p": p, "t": t})
    return pieces


def onto(p, origin, along, up):
    """Row coordinates (x along, y up; metres) into the world: origin + x * along + y * up (3-vectors)."""
    p = np.asarray(p, np.float64)
    return np.asarray(origin, np.float64) + p[:, :1] * np.asarray(along, np.float64) + p[:, 1:2] * np.asarray(up, np.float64)


def arc_row(p, pivot, radius, right, down, centre_x=0.0):
    """Row coordinates (x along, y up; metres) bent onto a circle about `pivot` (a 3-vector) in the plane of the unit
    vectors `right` and `down`: the baseline is the circle of `radius` (its lowest point at x = `centre_x`), x is arc
    length along it and y is toward the pivot, so a row hangs like a smile under the pivot and its letters fan out."""
    p = np.asarray(p, np.float64)
    a = (p[:, 0] - centre_x) / radius
    r = radius - p[:, 1]
    right, down = np.asarray(right, np.float64), np.asarray(down, np.float64)
    return np.asarray(pivot, np.float64) + (r * np.sin(a))[:, None] * right + (r * np.cos(a))[:, None] * down
