"""The toy paint app's pixel style (`grid`) on the GPU (mkr-post fx/paintapp.rs, shaders/fx_paintapp.wgsl): every shape it
draws on a frame planned here, in px, from the palette, and drawn there as pixel art on the grid (a cell is decided at
its middle: a shape's fill, its outline, or nothing). Nothing is drawn in Python: this module only works out where
things are on the frame (mkmmd.core.paintapp has the keys, the layout, the doubling, the strokes) and writes the op.

A frame's op: the picture drawn back into the canvas (`base`, the `picture` keys), the bucket's fills (each found
again on the grid round its seed and spread out from it, in its pattern), and five layers of shapes in order: the
paint on the canvas (stamps, the pencil's lines, the wacky brushes' trails, the firecracker, the sweep), a held
transition under the chrome, the chrome (the bar, the tool buttons, the tray and its sticker chart, the swatches, the
canvas's border), a held transition over it (a firecracker, a van or a mixer with `chrome = true`), and the glove. On
the frame before a firecracker, a van or a mixer the picture as it stands after the paint (or after the chrome) is
held by mkr-post for the transition's frames; a firecracker's `stays` stamps are drawn over the incoming shot after."""
import math

import numpy as np

from ..core import paintapp as PA
from ..core import tween as TW
from ..core import framefx as FX
from . import figure as GF
from . import pixels as GPX

PATTERN = {name: i for i, name in enumerate(PA.PATTERNS)}
CHECKER, ROWS = 6, 7             # fx_paintapp.wgsl's patterns: a one-cell checker (shadows, shades), rows
GLOVE = 0.15                     # the glove's length, short sides
FIRECRACKER = 0.1                # the firecracker's height on the canvas, short sides
SPARKS = 14                      # the fuse's sparks in the air at once
CONFETTI = 90                    # the firecracker's bits of confetti
SWEEP = 0.075                    # the sweeping eraser's rows, short sides high
VAN_SCALE = 0.5                  # the picture's size on the van's back
TOOL_PICK = 0.45                 # seconds before an action the glove clicks its tool's button, when there is time
BOOM_OPEN = 0.08                 # s from a firecracker's `at` to its last block leaving (the nearest go first)
BOOM_FLY = (0.08, 0.16)          # s a block flies out toward the lens before it is gone
STAY = 0.085                     # a stamp a firecracker leaves (`stays`), short sides across
STAY_FLY = 0.3                   # s it flies before it lands where it stays
STAY_FACE = (0.27, 0.06, 0.73, 0.47)   # where her face is kept clear of what stays (frame fractions: x0, y0, x1, y1)
MIX_SWIRL = 1.0                  # radians a mixer's block turns round its seam on its way in
MIX_TRAIL = 2                    # the copies a mixer's block drags behind it


# ================================================================================================= the pen
class Pen:
    """The shapes of a frame, eight vec4 each (fx_paintapp.wgsl, Shape), and the polygons' vertices."""

    def __init__(self, cell):
        self.c = float(cell)
        self.verts = []
        self.out = []

    def snap(self, x):
        return float(round(x / self.c) * self.c)

    def _put(self, kind, v1, v2, fill, fill2, line, width, box, v7, pattern=0, k=1, v0w=0.0):
        self.out.append([float(kind), float(pattern), float(k), float(v0w), *map(float, v1), *map(float, v2),
                         *map(float, fill), *map(float, fill2), *map(float, line), float(width), *map(float, box),
                         *map(float, v7)])

    @staticmethod
    def _fills(fill, fill2):
        f = (0.0, 0.0, 0.0, 0.0) if fill is None else (*fill, 1.0)
        g = (0.0, 0.0, 0.0, 0.0) if fill2 is None else (*fill2, 1.0)
        return f, g

    def _box(self, x, y, r, width):
        e = r + (width + 1.5) * self.c
        return (x - e, y - e, x + e, y + e)

    def box(self, x, y, hw, hh, fill=None, line=None, width=1.0, r=0.0, ang=0.0, fill2=None, pattern=0, k=1, opa=1.0):
        f, g = self._fills(fill, fill2)
        w = 0.0 if line is None else width
        self._put(0, (x, y, math.cos(ang), math.sin(ang)), (hw, hh, r, 0.0), f, g, line or (0, 0, 0), w,
                  self._box(x, y, math.hypot(hw, hh), w), (opa, 0, 0, 0), pattern, k)

    def rect(self, x0, y0, x1, y1, **kw):
        """A box by its edges (px): the cells whose middles lie inside."""
        self.box(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0), **kw)

    def ell(self, x, y, rx, ry, fill=None, line=None, width=1.0, ang=0.0, fill2=None, pattern=0, k=1, opa=1.0):
        f, g = self._fills(fill, fill2)
        w = 0.0 if line is None else width
        self._put(1, (x, y, math.cos(ang), math.sin(ang)), (rx, ry, 0.0, 0.0), f, g, line or (0, 0, 0), w,
                  self._box(x, y, max(rx, ry), w), (opa, 0, 0, 0), pattern, k)

    def seg(self, a, b, r, colour, opa=1.0, line=None, width=1.0):
        r = max(r, 0.55 * self.c)
        w = 0.0 if line is None else width
        x0, x1 = min(a[0], b[0]), max(a[0], b[0])
        y0, y1 = min(a[1], b[1]), max(a[1], b[1])
        e = r + (w + 1.5) * self.c
        self._put(2, (a[0], a[1], 1.0, 0.0), (b[0], b[1], r, 0.0), (*colour, 1.0), (0, 0, 0, 0), line or (0, 0, 0), w,
                  (x0 - e, y0 - e, x1 + e, y1 + e), (opa, 0, 0, 0))

    def poly(self, pts, fill=None, line=None, width=1.0, fill2=None, pattern=0, k=1, opa=1.0):
        pts = np.asarray(pts, np.float64)
        if len(pts) < 3:
            return
        f, g = self._fills(fill, fill2)
        w = 0.0 if line is None else width
        first = len(self.verts)
        self.verts += [[float(x), float(y)] for x, y in pts]
        e = (w + 1.5) * self.c
        self._put(3, (0, 0, 1, 0), (0, 0, 0, 0), f, g, line or (0, 0, 0), w,
                  (pts[:, 0].min() - e, pts[:, 1].min() - e, pts[:, 0].max() + e, pts[:, 1].max() + e),
                  (opa, len(pts), 0, 0), pattern, k, v0w=first)

    def line(self, pts, r, colour, opa=1.0):
        """A polyline of capsules `r` px round, its points thinned to about a cell apart."""
        pts = np.asarray(pts, np.float64)
        if len(pts) == 0:
            return
        keep = [pts[0]]
        for p in pts[1:]:
            if math.hypot(*(p - keep[-1])) >= 1.2 * self.c:
                keep.append(p)
        if len(keep) == 1 or math.hypot(*(pts[-1] - keep[-1])) > 0.0:
            keep.append(pts[-1])
        for a, b in zip(keep, keep[1:]):
            self.seg(a, b, r, colour, opa)

    def mapped(self, kind, M, v2zw, fill_a, line, width, box, v7, first=0.0):
        """A sprite (kind 4: `M` maps px to tile px) or a piece of the held picture (kind 5: to held px)."""
        self._put(kind, (M[0][0], M[0][1], M[0][2], M[1][0]), (M[1][1], M[1][2], *v2zw), (0, 0, 0, fill_a),
                  (0, 0, 0, 0), line or (0, 0, 0), 0.0 if line is None else width, box, v7, v0w=first)


class Xf:
    """A local frame: (lx, ly) units of `s` px about (x, y), turned `ang` radians (clockwise on the screen, y down),
    mirrored left for right with `flip`; `shadow` (a colour): every part drawn as a checker of it, a cell larger, a
    cell down and right, no outline."""

    def __init__(self, pen, x, y, s, ang=0.0, flip=False, shadow=None):
        self.pen, self.x, self.y, self.s, self.ang, self.flip, self.shadow = pen, x, y, s, ang, flip, shadow
        self.cs, self.sn = math.cos(ang), math.sin(ang)

    def shadowed(self, colour, cells=1.0):
        c = self.pen.c * cells
        return Xf(self.pen, self.x + c, self.y + c, self.s, self.ang, self.flip, colour)

    def p(self, lx, ly):
        lx = -lx if self.flip else lx
        return (self.x + self.s * (lx * self.cs - ly * self.sn), self.y + self.s * (lx * self.sn + ly * self.cs))

    def _kw(self, kw):
        if self.shadow is None:
            return kw, 0.0
        return {"fill": self.shadow, "pattern": CHECKER, "opa": kw.get("opa", 1.0)}, self.pen.c

    def box(self, lx, ly, hw, hh, r=0.0, a=0.0, **kw):
        kw, grow = self._kw(kw)
        a = -a if self.flip else a
        self.pen.box(*self.p(lx, ly), hw * self.s + grow, hh * self.s + grow, r=r * self.s, ang=a + self.ang, **kw)

    def ell(self, lx, ly, rx, ry, a=0.0, **kw):
        kw, grow = self._kw(kw)
        a = -a if self.flip else a
        self.pen.ell(*self.p(lx, ly), rx * self.s + grow, ry * self.s + grow, ang=a + self.ang, **kw)

    def seg(self, a, b, r, colour, line=None, opa=1.0):
        if self.shadow is not None:
            self.pen.seg(self.p(*a), self.p(*b), r * self.s + self.pen.c, self.shadow, opa)
            return
        self.pen.seg(self.p(*a), self.p(*b), r * self.s, colour, opa, line=line)

    def poly(self, pts, **kw):
        kw, _ = self._kw(kw)
        self.pen.poly([self.p(x, y) for x, y in pts], **kw)

    def line(self, pts, r, colour, opa=1.0):
        self.pen.line([self.p(x, y) for x, y in pts], max(r * self.s, 0.55 * self.pen.c), colour if self.shadow is None
                      else self.shadow, opa)


# ================================================================================================= the art
GRIP = np.array([-0.12, 0.8])                       # where the glove holds a tool, glove units
AWAY = np.array([-0.42, 0.91]) / math.hypot(0.42, 0.91)   # and the way the tool points out of it, down and left
HELD = {                         # the tool in the glove: where its tip (the hot spot) is, glove units
    "pencil": tuple(GRIP + 0.46 * AWAY), "stamp": tuple(GRIP + np.array([0.0, 0.4])),
    "firecracker": tuple(GRIP + 0.34 * AWAY), "eraser": tuple(GRIP + 0.3 * AWAY), "brush": tuple(GRIP + 0.44 * AWAY),
    "bucket": tuple(GRIP + np.array([-0.05, 0.42])),
}


def art_glove(xf, P, press=0.0, tool=None):
    """The glove pointing up, its fingertip at the origin, about 1 long: the index finger, the tops of three fingers
    folded beside it, the back of the hand with three lines on it, the thumb at its side, a cuff; the tool in hand
    (HELD) gripped under the thumb."""
    s = 1.0 - 0.08 * press
    sh = xf.shadowed(P["text"])
    _glove_parts(sh, P, s)
    if tool in HELD:
        art_held(sh, P, tool)
        art_held(xf, P, tool)
    _glove_parts(xf, P, s)


def _glove_parts(part, P, s):
    S, T = P["surface"], P["text"]
    part.seg((0.0, 0.08 * s), (0.0, 0.5), 0.085, S, line=T)
    for x, y in ((0.165, 0.36), (0.315, 0.41), (0.445, 0.48)):
        part.seg((x, y), (x, 0.62), 0.075, S, line=T)
    part.box(0.22, 0.73, 0.3, 0.2, r=0.12, fill=S, line=T)
    if part.shadow is None:
        for x in (0.14, 0.24, 0.34):
            part.seg((x, 0.68), (x, 0.8), 0.0, T)
    part.box(0.22, 0.98, 0.25, 0.07, r=0.03, fill=S, line=T)
    part.seg((-0.04, 0.86), (-0.17, 0.66), 0.075, S, line=T)


def art_held(xf, P, tool):
    """The tool in the glove (drawn under the glove's parts), its tip at HELD[tool]."""
    T = P["text"]
    G, d = GRIP, AWAY
    n = np.array([-d[1], d[0]])
    ang = math.atan2(d[1], d[0]) - 0.5 * math.pi       # a box's long side along d
    if tool == "pencil":
        a, b, tip = G - 0.22 * d, G + 0.26 * d, np.array(HELD["pencil"])
        xf.seg(G - 0.32 * d, a, 0.075, P["rose"], line=T)
        xf.seg(a, b, 0.075, P["gold"], line=T)
        xf.poly([b + 0.075 * n, b - 0.075 * n, tip], fill=P["overlay"], line=T)
        xf.poly([tip + 0.3 * (b - tip) + 0.025 * n, tip + 0.3 * (b - tip) - 0.025 * n, tip], fill=T)
    elif tool == "stamp":
        xf.ell(G[0], G[1] - 0.02, 0.1, 0.08, fill=P["love"], line=T)
        xf.box(G[0], G[1] + 0.14, 0.04, 0.12, fill=P["gold"], line=T)
        xf.box(G[0], G[1] + 0.31, 0.17, 0.06, r=0.02, fill=P["pine"], line=T)
        xf.box(G[0], G[1] + 0.38, 0.15, 0.02, fill=T)
    elif tool == "firecracker":
        c = G + 0.1 * d
        xf.box(c[0], c[1], 0.075, 0.24, a=ang, fill=P["love"], fill2=P["gold"], pattern=ROWS, k=3, line=T)
        top = G - 0.14 * d
        xf.line([tuple(top), tuple(top - 0.08 * d + 0.06 * n), tuple(top - 0.12 * d + 0.14 * n)], 0.0, T)
    elif tool == "eraser":
        c = G + 0.1 * d
        xf.box(c[0], c[1], 0.12, 0.2, r=0.03, a=ang, fill=P["rose"], line=T)
        c2 = G + 0.0 * d
        xf.box(c2[0], c2[1], 0.125, 0.1, a=ang, fill=P["surface"], line=T)
    elif tool == "brush":
        xf.seg(tuple(G - 0.25 * d), tuple(G + 0.22 * d), 0.05, P["iris"], line=T)
        c = G + 0.33 * d
        xf.ell(c[0], c[1], 0.08, 0.12, a=ang, fill=P["love"], line=T)
    elif tool == "bucket":
        x, y = G[0] - 0.05, G[1]
        xf.poly([(x - 0.2, y + 0.12), (x + 0.2, y + 0.12), (x + 0.15, y + 0.42), (x - 0.15, y + 0.42)], fill=P["foam"],
                line=T)
        xf.line([(x - 0.18, y + 0.12), (x, y), (x + 0.18, y + 0.12)], 0.0, T)


def art_icon(xf, P, tool):
    """A tool button's picture, in a box -0.5 .. 0.5."""
    T = P["text"]
    if tool == "pencil":
        d = np.array([1.0, -1.0]) / math.sqrt(2.0)
        n = np.array([-d[1], d[0]])
        a, b = np.array([-0.18, 0.18]), np.array([0.2, -0.2])
        xf.seg(a - 0.12 * d, a, 0.09, P["rose"], line=T)
        xf.seg(a, b, 0.09, P["gold"], line=T)
        tip = b + 0.2 * d
        xf.poly([b + 0.09 * n, b - 0.09 * n, tip], fill=P["overlay"], line=T)
        xf.poly([tip - 0.07 * d + 0.03 * n, tip - 0.07 * d - 0.03 * n, tip], fill=T)
    elif tool == "brush":
        xf.seg((0.28, -0.3), (0.0, 0.05), 0.06, P["iris"], line=T)
        xf.ell(-0.08, 0.16, 0.12, 0.16, a=0.6, fill=P["love"], line=T)
        for (x, y), c in zip(((-0.32, -0.2), (-0.2, -0.36), (0.3, 0.3)), ("gold", "foam", "gold")):
            xf.poly([(x + 0.09 * math.cos(a) * r, y + 0.09 * math.sin(a) * r)
                     for a, r in zip(np.arange(8) * math.pi / 4, [1, 0.4] * 4)], fill=P[c])
    elif tool == "bucket":
        xf.poly([(-0.28, -0.12), (0.24, -0.12), (0.17, 0.32), (-0.21, 0.32)], fill=P["foam"], line=T)
        xf.ell(-0.02, -0.12, 0.26, 0.07, fill=P["gold"], line=T)
        xf.line([(-0.26, -0.12), (-0.18, -0.34), (0.16, -0.34), (0.22, -0.12)], 0.0, T)
        xf.ell(0.3, 0.12, 0.06, 0.12, fill=P["gold"], line=T)
    elif tool == "stamp":
        xf.ell(0.0, -0.26, 0.13, 0.1, fill=P["love"], line=T)
        xf.box(0.0, -0.06, 0.05, 0.12, fill=P["gold"], line=T)
        xf.box(0.0, 0.16, 0.3, 0.1, r=0.03, fill=P["pine"], line=T)
        xf.box(0.0, 0.3, 0.26, 0.03, fill=T)
    elif tool == "eraser":
        xf.box(0.0, 0.0, 0.32, 0.18, r=0.04, a=-0.5, fill=P["rose"], line=T)
        xf.box(0.1, -0.05, 0.16, 0.18, a=-0.5, fill=P["surface"], line=T)
    elif tool == "firecracker":
        xf.box(-0.06, 0.08, 0.13, 0.28, fill=P["love"], fill2=P["gold"], pattern=ROWS, k=3, line=T)
        xf.line([(-0.06, -0.2), (0.02, -0.3), (0.14, -0.3)], 0.0, T)
        xf.poly([(0.2 + 0.12 * math.cos(a) * r, -0.32 + 0.12 * math.sin(a) * r)
                 for a, r in zip(np.arange(10) * math.pi / 5, [1, 0.45] * 5)], fill=P["gold"], line=T)
    elif tool == "van":
        xf.box(-0.1, -0.02, 0.24, 0.18, fill=P["gold"], line=T)
        xf.box(0.25, 0.05, 0.12, 0.11, r=0.03, fill=P["pine"], line=T)
        xf.box(0.27, 0.0, 0.06, 0.04, fill=P["foam"])
        for x in (-0.2, 0.22):
            xf.ell(x, 0.2, 0.09, 0.09, fill=T)
            xf.ell(x, 0.2, 0.035, 0.035, fill=P["muted"])
    elif tool == "mixer":
        xf.poly([(-0.24, -0.22), (0.24, -0.22), (0.17, 0.3), (-0.17, 0.3)], fill=P["surface"], line=T)
        xf.box(0.0, -0.28, 0.27, 0.06, fill=P["iris"], line=T)
        for (x, y), c in zip(((-0.08, 0.16), (0.08, 0.16), (0.0, 0.0)), ("love", "gold", "pine")):
            xf.box(x, y, 0.07, 0.07, fill=P[c])
    elif tool == "undo":
        xf.ell(0.0, 0.0, 0.32, 0.32, fill=P["gold"], line=T)
        xf.ell(-0.11, -0.08, 0.04, 0.07, fill=T)
        xf.ell(0.11, -0.08, 0.04, 0.07, fill=T)
        xf.line([(-0.15, 0.1), (-0.06, 0.18), (0.06, 0.18), (0.15, 0.1)], 0.0, T)


def art_shape(xf, P, shape, colour, opa=1.0, shadow=True, j=0, filled=True):
    """A drawn stamp, about 1 across: its checker shadow, its fill and its `text` outline (a hanamaru: a red-pen line);
    not `filled`: its outline alone (a lit stamp gone out)."""
    T = P["text"]
    if shape == "hanamaru":
        xf.line(PA.stroke("hanamaru", 140), 0.022, P["love"], opa)
        return
    polys = PA.outline(shape)
    if shape == "footprint" and j % 2 == 1:
        xf = Xf(xf.pen, xf.x, xf.y, xf.s, xf.ang, not xf.flip, xf.shadow)
    if shadow and filled:
        sh = xf.shadowed(T)
        for p in polys:
            sh.poly(p, opa=opa)
    for p in polys:
        xf.poly(p, fill=colour if filled else None, line=T, opa=opa)


def art_sparkles(pen, P, fx, j, age, centre, size):
    """The sparkles round a stamp `age` s after it lands: little four-point stars of whole cells."""
    for dx, dy, s, ang, k, alpha in PA.sparkles(fx, j, age):
        r = s * size
        if r < pen.c or alpha <= 0.0:
            continue
        x, y = pen.snap(centre[0] + dx * size), pen.snap(centre[1] + dy * size)
        col = P[PA.ACCENTS[k]]
        pen.box(x, y, r, 0.5 * pen.c, fill=col, opa=alpha)
        pen.box(x, y, 0.5 * pen.c, r, fill=col, opa=alpha)


# ================================================================================================= the plan
def _state(ffx, fx):
    """The entry's plan kept for the run: its layout, the glove's stops and the tools in hand, the doubling."""
    memo = ffx.__dict__.setdefault("_paintgrid", {})
    if fx["index"] in memo:
        return memo[fx["index"]]
    st = ffx._pa[fx["index"]]
    lay = PA.grid_layout(fx, ffx.size)
    w, h = ffx.size
    short = min(w, h)
    c = lay["cell"]
    snap = lambda v: float(round(v / c) * c)      # noqa: E731
    ev = []                                       # (start, end, tool, place: (x, y) or a function of t, click)
    sp = fx["stamps"]
    for it in st["hist"]["items"]:
        if it["kind"] == "stamp":
            ev.append((it["t"], it["t"], "stamp", PA.stamp_spot(fx, lay_canvas(lay), it["j"]),
                       True))
        else:
            g = int(round(it["t"] * ffx.fps)) + ffx.frame0
            ev.append((it["t"], it["t"], "bucket", ffx._pa_seed(fx, it["j"], g), True))
    for t in st["times"]["undo"]:
        ev.append((t, t, "undo", _middle(_tool_box(lay, "undo")), True))
    for e in fx["eraser"]:
        if e["mode"] == "boom":
            ev.append((e["at"] - e["fuse"], e["at"] - e["fuse"], "firecracker", _frac(e["center"], (w, h)), True))
        elif e["mode"] == "sweep":
            path = sweep_path(lay, short)
            ev.append((e["at"], e["at"] + e["dur"], "eraser",
                       lambda t, e=e, path=path: PA.along(path, (t - e["at"]) / e["dur"]), False))
        elif e["mode"] == "van":
            x0, y0, x1, y1 = lay["canvas"]
            ev.append((e["at"] - 0.05, e["at"] - 0.05, "van", (0.5 * (x0 + x1), 0.62 * y0 + 0.38 * y1), True))
    for k, p in enumerate(fx["pencil"]):
        path = pencil_path(p, (w, h))
        ev.append((p["t"], p["t"] + p["dur"], "pencil",
                   lambda t, p=p, path=path: PA.along(path, (t - p["t"]) / p["dur"]), False))
    for b in fx["brush"]:
        ev.append((b["from"], b["from"], "brush", None, False))
    if fx["cursor"] is not None:
        for kk in fx["cursor"]["keys"]:
            ev.append((kk["t"], kk["t"], kk.get("tool"), _frac(kk["at"], (w, h)), kk["click"]))
    ev.sort(key=lambda e: e[0])
    stops, follows, clicks, tools = [(fx["from"], lay["home"])], [], [], [(-math.inf, "pencil")]
    tool, prev = "pencil", fx["from"]
    for a, z, need, place, click in ev:
        if need is not None and need != tool:
            room = a - prev
            if room >= 0.3 and fx["chrome"] is not None:
                tp = a - min(TOOL_PICK, 0.5 * room)
                stops.append((tp, _middle(_tool_box(lay, need))))
                clicks.append(tp)
                tools.append((tp, need))
            else:
                tools.append((a, need))
            tool = need
        if place is None:
            prev = max(prev, z)
            continue
        if callable(place):
            follows.append((a, z, place))
            stops += [(a, place(a)), (z, place(z))]
        else:
            stops.append((a, place))
        if click:
            clicks.append(a)
        if need == "firecracker":                 # set down, the glove backs off to its rest, its hand empty
            stops.append((a + 0.25, lay["home"]))
            tools.append((a + 0.05, None))
            tool = None
        prev = max(prev, z)
    stops.sort(key=lambda s: s[0])
    out = {"lay": lay, "stops": stops, "follows": follows, "clicks": sorted(clicks), "tools": sorted(tools),
           "double": None, "tiles": {}, "snap": snap}
    if sp is not None and sp.get("double") is not None:
        ts = sp["double"]["times"]
        before = [it for it in st["hist"]["items"] if it["kind"] == "stamp" and it["t"] <= ts[0]]
        if before:
            it = before[-1]
            spot = PA.stamp_spot(fx, lay_canvas(lay), it["j"])
            out["double"] = {"j": it["j"], "times": ts, "how": PA.doubling(ts, lay["canvas"], spot)}
    memo[fx["index"]] = out
    return out


def lay_canvas(lay):
    """The grid layout as PA.stamp_spot reads a layout (its canvas, size and short side)."""
    return {"canvas": lay["canvas"], "size": lay["size"], "short": min(lay["size"])}


def _frac(p, size):
    return (p[0] * size[0], p[1] * size[1])


def _middle(b):
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _tool_box(lay, tool):
    for t, b in lay["tools"]:
        if t == tool:
            return b
    raise KeyError(tool)


def sweep_path(lay, short):
    """The sweeping eraser's way over the canvas: rows SWEEP short sides high, back and forth from the top."""
    x0, y0, x1, y1 = lay["canvas"]
    hR = max(lay["cell"], float(round(SWEEP * short / lay["cell"]) * lay["cell"]))
    n = max(int(math.ceil((y1 - y0) / hR)), 1)
    pts = []
    for i in range(n):
        y = min(y0 + (i + 0.5) * hR, y1 - 0.5 * hR)
        pts += [(x0, y), (x1, y)] if i % 2 == 0 else [(x1, y), (x0, y)]
    return np.asarray(pts, np.float64)


def pencil_path(p, size):
    """A pencil line in px: its shape (or points) wobbled, sized, turned and placed."""
    w, h = size
    short = min(w, h)
    if p["points"] is not None:
        path = np.asarray([(x * w, y * h) for x, y in p["points"]], np.float64)
        path = PA._densify(path, 200)
        return PA.wobble(path, p["wobble"] * short, p["seed"])
    path = PA.wobble(PA.stroke(p["shape"], 200), p["wobble"], p["seed"])
    a = math.radians(p["angle"])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return path @ R.T * (p["size"] * short) + np.array([p["at"][0] * w, p["at"][1] * h])


def _glide(gs, t, travel):
    for a, z, f in gs["follows"]:
        if a <= t <= z:
            return f(t)
    return PA.glide(gs["stops"], t, travel)


# ================================================================================================= a frame
def ops(ffx, fx, frame):
    if ffx.paths is None or ffx.paths.scratch is None:
        return None
    t = ffx._t(frame)
    st, gs = ffx._pa[fx["index"]], _state(ffx, fx)
    lay = gs["lay"]
    P = fx["pix"]
    w, h = ffx.size
    pen = Pen(lay["cell"])
    c = pen.c
    tiles = []
    op = {"op": "paintapp", "cell": int(lay["cell"]), "base": None, "fills": [], "layers": [], "verts": pen.verts,
          "tiles": tiles, "held": None}
    vin = PA.chrome_in(fx, t)
    shown = vin is not None and vin > 0.0
    canvas = lay["canvas"] if vin is not None else (0.0, 0.0, float(w), float(h))
    # ---- the picture drawn back
    s = PA.picture_scale(fx, t)
    if s < 0.999:
        cx0, cy0, cx1, cy1 = canvas
        fit = min((cx1 - cx0) / w, (cy1 - cy0) / h)
        k = TW.clamp01((1.0 - s) / max(1.0 - fit, 1e-6))
        mx = 0.5 * w + (0.5 * (cx0 + cx1) - 0.5 * w) * k
        my = 0.5 * h + (0.5 * (cy0 + cy1) - 0.5 * h) * k
        r = [pen.snap(mx - 0.5 * s * w), pen.snap(my - 0.5 * s * h), pen.snap(mx + 0.5 * s * w),
             pen.snap(my + 0.5 * s * h)]
        op["base"] = {"rect": r, "canvas": list(canvas), "back": P["base"], "shadow": P["text"], "offset": 1.0}
    # ---- fills
    for it in st["hist"]["items"]:
        if it["kind"] != "fill":
            continue
        fs = PA.fill_state(fx, it, t)
        if fs is None or fs[0] <= 0.0 or fs[1] <= 0.0:
            continue
        bu = fx["bucket"]
        x, y = ffx._pa_seed(fx, it["j"], frame)
        gw, gh = int(math.ceil(w / c)), int(math.ceil(h / c))
        op["fills"].append({"seed": [int(min(max(x // c, 0), gw - 1)), int(min(max(y // c, 0), gh - 1))],
                            "tol": bu["tolerance"], "radius": float(fs[0] * (gw + gh)), "opacity": float(fs[1]),
                            "pattern": PATTERN[bu["pattern"]], "k": int(bu["cells"]),
                            "first": PA.fill_colour(fx, it["j"]),
                            "second": None if bu["pattern"] == "flat" else bu["ground"], "rounds": 6})
    # ---- layer 0: the paint (over the picture's own outline when it is drawn back)
    if op["base"] is not None:
        r = op["base"]["rect"]
        pen.rect(r[0] - c, r[1] - c, r[2] + c, r[3] + c, line=P["text"], width=1.0)
    _paint(ffx, fx, st, gs, pen, P, t, frame, canvas, tiles)
    layers = [pen.out]
    # ---- the transitions and the chrome
    held_e = None
    for e in fx["eraser"]:
        if e["mode"] in PA.HELD_MODES and e["frame"] - 1 <= frame < e["frame"] + e["frames"]:
            held_e = e
    under, chrome, over = [], [], []
    if held_e is not None and frame >= held_e["frame"]:
        pen.out = []
        u = (frame - held_e["frame"]) / float(held_e["frames"])
        if held_e["mode"] == "mixer":
            held_e = {**held_e, "seam_px": _seam(ffx, fx, held_e)}
        if held_e.get("clear") is not None:
            j = next(q for q, x in enumerate(fx["eraser"]) if x["at"] == held_e["at"] and x["mode"] == held_e["mode"])
            held_e = {**held_e, "clear_px": _clear_at(ffx, fx, j, held_e, frame)}
        rest = {"boom": _boom, "van": _van, "mixer": _mixer}[held_e["mode"]](fx, pen, P, held_e, u, (w, h), ffx.fps)
        (over if held_e["chrome"] else under).extend(pen.out)
        op["held"] = {"key": f"paintapp{fx['index']}-{held_e['frame']}", "of": held_e["frame"] - 1, "hold": False,
                      "after": -2}
    else:
        rest = None
    if shown:
        pen.out = []
        _chrome(fx, st, gs, pen, P, t, vin)
        chrome = pen.out
    pen.out = []
    for j, e in enumerate(fx["eraser"]):
        if e["stays"] and frame >= e["frame"]:
            land = now = None
            if e["clear"] is not None:
                g = min(e["frame"] + int(round((0.08 + STAY_FLY) * ffx.fps)), fx["f1"] - 1)
                land, now = _clear_at(ffx, fx, j, e, g), _clear_at(ffx, fx, j, e, frame)
            _stays(fx, pen, P, e, (frame - e["frame"] + 1) / ffx.fps, (w, h), land, now)
    blown = vin is not None and vin <= 0.0 and any(e["chrome"] and e["mode"] in ("boom", "van") and e["at"] <= t
                                                   for e in fx["eraser"])
    if fx["cursor"] is not None and not blown:       # the glove goes with a canvas blown or driven off whole
        _glove(fx, gs, pen, P, t)
    layers += [under, chrome, over, pen.out]
    op["layers"] = [{"shapes": l} for l in layers]
    if rest is not None:
        op["layers"][3 if held_e["chrome"] else 1]["rest"] = rest
    if held_e is not None and frame == held_e["frame"] - 1:
        op["held"] = {"key": f"paintapp{fx['index']}-{held_e['frame']}", "of": frame, "hold": True,
                      "after": 2 if held_e["chrome"] else 0}
    return [op]


def _paint(ffx, fx, st, gs, pen, P, t, frame, canvas, tiles):
    """The paint on the canvas, in the order it landed: stamps (and a doubling's copies), pencil lines, the firecracker
    and its fuse, the sweep, the brushes' trails over them."""
    w, h = ffx.size
    short = float(min(w, h))
    c = pen.c
    todo = []
    for it in st["hist"]["items"]:
        if it["kind"] == "stamp":
            todo.append((it["t"], "stamp", it))
    for p in fx["pencil"]:
        todo.append((p["t"], "pencil", p))
    for e in fx["eraser"]:
        if e["mode"] == "sweep":
            todo.append((e["at"], "sweep", e))
        if e["mode"] == "boom":
            todo.append((e["at"] - e["fuse"], "firecracker", e))
    todo.sort(key=lambda x: x[0])
    for t0, kind, x in todo:
        if t < t0:
            continue
        if kind == "stamp":
            state = PA.stamp_state(fx, x, t)
            if state is None or state[0] <= 1e-3 or state[2] <= 0.0:
                continue
            _stamp(ffx, fx, st, gs, pen, P, x, t, state, tiles)
        elif kind == "pencil":
            if any(e["mode"] in ("boom", "van") and x["t"] < e["at"] <= t for e in fx["eraser"]):
                continue
            path = pencil_path(x, (w, h))
            u = (t - x["t"]) / x["dur"]
            pen.line(PA.upto(path, u), 0.5 * x["width"] * c, x["color"])
        elif kind == "sweep":
            _sweep(fx, gs, pen, P, x, t, short)
        elif kind == "firecracker" and t < x["at"]:
            _firecracker(pen, P, x, t, (w, h), frame)
    for j, b in enumerate(fx["brush"]):
        _brush(ffx, fx, pen, P, j, b, frame)


def _stamp(ffx, fx, st, gs, pen, P, it, t, state, tiles):
    sp = fx["stamps"]
    w, h = ffx.size
    short = float(min(w, h))
    scale, turn, alpha, age = state
    j = it["j"]
    x, y = PA.stamp_spot(fx, lay_canvas(gs["lay"]), j)
    x, y = x + sp["scroll"][0] * short * age, y + sp["scroll"][1] * short * age
    size = sp["size"] * short
    turns = sp.get("turn") or [0.0]
    ang = math.radians(-(PA.stamp_angle(fx, j) + turn + turns[j % len(turns)]))
    places = [(x, y, size * scale, ang, 1.0)]
    d = gs["double"]
    if d is not None and d["j"] == j:
        places = _copies(d, gs["lay"], (x, y), size * scale, ang, t)
    colour = sp["color"][j % len(sp["color"])]
    for px, py, sz, a, opa in places:
        px, py = pen.snap(px), pen.snap(py)
        if sp["shape"] is not None:
            shape = sp["shape"][j % len(sp["shape"])]
            filled = shape != "arrow" or sp.get("lit") is None or age < sp["lit"]      # an arrow lit on its beat
            art_shape(Xf(pen, px, py, sz, a), P, sp["shape"][j % len(sp["shape"])], colour, alpha * opa, j=j,
                      filled=filled)
        else:
            _sprite(ffx, fx, st, gs, pen, P, it, px, py, sz / size, a, alpha * opa, tiles)
    if age < PA.SPARKLE:
        art_sparkles(pen, P, fx, j, age, (pen.snap(x), pen.snap(y)), size)


def _copies(d, lay, spot, size, ang, t):
    """Where a doubling stamp's copies are at clip second `t`: [(x, y, size, angle, opacity)]."""
    times = d["times"]
    cols, rows, order, (oc, orow) = d["how"]
    n, fly = PA.copies_at(times, t)
    if t < times[0] - PA.DOUBLE_IN:
        return [(spot[0], spot[1], size, ang, 1.0)]
    x0, y0, x1, y1 = lay["canvas"]
    cw, chh = (x1 - x0) / cols, (y1 - y0) / rows
    N = 1 << len(times)
    final = 0.9 * min(cw, chh)

    def place(i):
        a, b = order[i]
        return x0 + ((a + oc) % cols + 0.5) * cw, y0 + ((b + orow) % rows + 0.5) * chh

    def size_at(m):
        return max(final, min(size, final * math.sqrt(N / m)))
    prev = max(n // 2, 1)
    sz = size_at(prev) + (size_at(n) - size_at(prev)) * fly
    out = []
    for i in range(n):
        px, py = place(i)
        if i == 0 and n == 2 and t < times[0]:   # the first copy leaves the stamp's own spot for its cell
            px, py = spot[0] + (px - spot[0]) * fly, spot[1] + (py - spot[1]) * fly
        if i >= prev:                             # a new copy flies out of its parent
            qx, qy = place(i - prev)
            px, py = qx + (px - qx) * fly, qy + (py - qy) * fly
        out.append((px, py, sz * (0.6 + 0.4 * fly if i >= prev else 1.0), ang, 1.0))
    return out


def _sprite(ffx, fx, st, gs, pen, P, it, x, y, scale, ang, opa, tiles):
    """A registry sprite stamped: its tile sampled at the cells' middles, a `text` outline round it."""
    tile = ffx._pa_tile(fx, st, it["j"])
    th, tw = tile.a.shape
    key = ("paintgrid", id(tile), tw, th)
    if key not in gs["tiles"]:
        gs["tiles"][key] = GF.tile_files(ffx, tile, ("paintgrid", str(st["files"][PA.stamp_pick(fx, it["j"],
                                                                                    len(st["files"]))]), tw, th))
    made = gs["tiles"][key]
    first = sum(t["size"][0] * t["size"][1] for t in tiles)
    for k, t in enumerate(tiles):
        if t["rgba"] == made["rgba"]:
            first = sum(q["size"][0] * q["size"][1] for q in tiles[:k])
            break
    else:
        tiles.append({"rgba": made["rgba"], "size": made["size"]})
    s = max(scale, 1e-3)
    cs, sn = math.cos(ang), math.sin(ang)
    M = [[cs / s, sn / s, 0.5 * tw - (cs * x + sn * y) / s], [-sn / s, cs / s, 0.5 * th - (-sn * x + cs * y) / s]]
    r = 0.5 * math.hypot(tw, th) * s + 2 * pen.c
    pen.mapped(4, M, (tw, th), opa, P["text"], 1.0, (x - r, y - r, x + r, y + r), (0, 0, 0, 0), first)


def _sweep(fx, gs, pen, P, e, t, short):
    """The canvas swept clean to its colour, row by row, as far as the eraser has gone."""
    lay = gs["lay"]
    x0, y0, x1, y1 = lay["canvas"]
    path = sweep_path(lay, short)
    hR = max(pen.c, float(round(SWEEP * short / pen.c) * pen.c))
    u = TW.clamp01((t - e["at"]) / e["dur"])
    n = len(path) // 2
    done = u * n
    i = int(done)
    if i > 0:
        pen.rect(x0, y0, x1, min(y0 + i * hR, y1), fill=P["base"])
    if i < n:
        f = done - i
        ya, yb = y0 + i * hR, min(y0 + (i + 1) * hR, y1)
        xa, xb = (x0, x0 + f * (x1 - x0)) if i % 2 == 0 else (x1 - f * (x1 - x0), x1)
        if xb - xa > 0.0:
            pen.rect(pen.snap(xa), ya, pen.snap(xb), yb, fill=P["base"])


def _firecracker(pen, P, e, t, size, frame):
    """The firecracker set down on the canvas: a tube in bands, its fuse burning down, spitting pixels."""
    w, h = size
    short = float(min(w, h))
    c = pen.c
    x, y = pen.snap(e["center"][0] * w), pen.snap(e["center"][1] * h)
    H = FIRECRACKER * short
    xf = Xf(pen, x, y, H)
    for part in (xf.shadowed(P["text"]), xf):
        part.box(0.0, 0.0, 0.16, 0.5, r=0.04, fill=P["love"], fill2=P["gold"], pattern=ROWS, k=3, line=P["text"])
        part.box(0.0, -0.5, 0.18, 0.05, fill=P["muted"], line=P["text"])
    u = TW.clamp01((t - (e["at"] - e["fuse"])) / max(e["fuse"], 1e-6))
    pts = [(0.0, -0.55), (0.06, -0.72), (0.2, -0.8), (0.3, -0.92)]
    keep = max(1.0 - u, 0.05)
    path = PA.upto(PA._densify(np.array(pts), 30), keep)
    xf.line(path, 0.0, P["text"])
    tip = xf.p(*path[-1])
    rng = np.random.default_rng([frame, 61])
    for k in range(SPARKS):
        age = (k + rng.uniform(0.0, 1.0)) / SPARKS * 0.25
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = age * short * rng.uniform(0.25, 0.6)
        sx = pen.snap(tip[0] + r * math.cos(a))
        sy = pen.snap(tip[1] + r * math.sin(a) - 0.3 * r + 2.0 * short * age * age)
        col = P[("gold", "love", "rose", "gold")[k % 4]]
        pen.box(sx, sy, 0.5 * c, 0.5 * c, fill=col)
    pen.box(pen.snap(tip[0]), pen.snap(tip[1]), c, c, fill=P["gold"])


def sticker_point(ffx, fx, sheet, g, p):
    """`p` (px on the frame of the take a sheet's live sticker shows) where that sticker shows it on frame `g`: the
    sheet's own map of the figure (set in, moved, scaled, slapped) and its desk's drift, as `pixels` lays her."""
    sh = GPX.sheet_of(ffx, {"sheet": sheet, "index": fx["index"], "kind": fx["kind"]})
    M, _ = ffx._figure_map(sh, g, ffx._sheet_state(sh))
    M = FX.compose(ffx.desk(sh, ffx._t(g)), M)
    return (M[0][0] * p[0] + M[0][1] * p[1] + M[0][2], M[1][0] * p[0] + M[1][1] * p[1] + M[1][2])


def _brush(ffx, fx, pen, P, j, b, frame):
    """A wacky brush's trail along its point's way over the last `life` s: stars, bubbles or drips."""
    fps = ffx.fps
    t = ffx._t(frame)
    if t < b["from"]:
        return
    n = int(b["life"] * fps)
    w, h = ffx.size
    short = float(min(w, h))
    c = pen.c
    every = {"stars": 4, "bubbles": 6, "drip": 5}[b["kind"]]
    for k in range(n, -1, -1):
        g = frame - k
        tg = ffx._t(g)
        if tg < b["from"] or tg > b["to"] or (g % every) != 0:
            continue
        if b["at"]["mode"] == "point":
            try:
                (x, y), _ = ffx._point_of(f"{FX.point_key(fx)}w{j}", g)
            except (KeyError, IndexError, FileNotFoundError, ValueError):
                continue
            if b["sheet"] is not None:
                x, y = sticker_point(ffx, fx, b["sheet"], g, (x, y))
        else:
            x, y = b["at"]["at"][0] * w, b["at"]["at"][1] * h
        age = k / fps
        u = age / b["life"]
        col = b["color"][(g // every) % len(b["color"])]
        x, y = pen.snap(x), pen.snap(y)
        if b["kind"] == "stars":
            s = 0.075 * short * (1.0 - 0.6 * u)
            art_shape(Xf(pen, x, y, s, 0.3 * g), P, "star", col, shadow=False)
        elif b["kind"] == "bubbles":
            r = 0.02 * short * (1.0 + 1.5 * u)
            pen.ell(x, pen.snap(y - 0.08 * short * age), r, r, line=col, width=1.0)
        else:
            pen.seg((x, y), (x, pen.snap(y + 0.12 * short * u * u)), 0.6 * c, col)
            pen.ell(x, pen.snap(y + 0.12 * short * u * u), c, 1.4 * c, fill=col)


def _blocks(e, size, c):
    """The held picture cut into blocks of `blocks` cells: (block px, columns, rows, the blocks' middles (n, 2))."""
    w, h = size
    B = e["blocks"] * c
    cols, rows = int(math.ceil(w / B)), int(math.ceil(h / B))
    C = np.stack(np.meshgrid((np.arange(cols) + 0.5) * B, (np.arange(rows) + 0.5) * B), -1).reshape(-1, 2)
    return B, cols, rows, C


def _piece(pen, C, B, x, y, k, ang, line, width):
    """The held picture's block about `C` drawn at (x, y), `k` times its size, turned `ang`."""
    cs, sn = math.cos(ang), math.sin(ang)
    cx, cy = C
    M = [[cs / k, sn / k, cx - (cs * x + sn * y) / k], [-sn / k, cs / k, cy - (-sn * x + cs * y) / k]]
    r = 0.75 * B * k + 2 * pen.c
    pen.mapped(5, M, (k, 0.0), 1.0, line, width, (x - r, y - r, x + r, y + r),
               (cx - 0.5 * B, cy - 0.5 * B, cx + 0.5 * B, cy + 0.5 * B))


def _boom(fx, pen, P, e, u, size, fps):
    """The firecracker gone off, `u` of the way through: the held picture in blocks of the grid flying out from its
    point toward the lens, tumbling and growing, bits of confetti with them; the blocks not yet gone rest where they
    were (the incoming shot under it). Quick, so what is under it is seen ON its `at`: ON that frame the blocks round
    the point are already off, all are by BOOM_OPEN s, and each is out of the frame or gone BOOM_FLY s after it left.
    The rest flags of the blocks."""
    w, h = size
    short = float(min(w, h))
    c = pen.c
    B, cols, rows, C = _blocks(e, size, c)
    P0 = np.array([e["center"][0] * w, e["center"][1] * h])
    rng = np.random.default_rng([fx["seed"], fx["index"], 71, int(e["frame"])])
    n = cols * rows
    jit, fly = rng.uniform(0.0, 0.025, n), rng.uniform(*BOOM_FLY, n)
    spin = rng.uniform(-540.0, 540.0, n)
    kick = rng.normal(0.0, 1.0, (n, 2)) * 0.4 * short
    d = np.hypot(*(C - P0).T)
    t0 = BOOM_OPEN * (d / max(d.max(), 1.0)) ** 1.5 + jit
    cl = e.get("clear_px")
    if cl is not None:                            # her face: its blocks are off by the third frame and stay off
        near = np.hypot(*(C - np.array(cl[0])).T) < cl[1] + 0.75 * B
        t0 = np.where(near, np.minimum(t0, 2.0 / fps), t0)
    a = u * e["dur"] + 1.0 / fps                  # ON `at` the frame is already a frame into it
    flags, pieces = [], []
    for i in range(n):
        if a <= t0[i]:
            flags.append(1)
            continue
        flags.append(0)
        s = (a - t0[i]) / fly[i]
        if s >= 1.0:
            continue
        k = 1.0 + 0.9 * s                         # toward the lens
        pos = P0 + (C[i] - P0) * k * (1.0 + 2.5 * s) + kick[i] * s
        if cl is not None and a >= 4.0 / fps and \
                math.hypot(pos[0] - cl[0][0], pos[1] - cl[0][1]) < cl[1] + 0.75 * B * k + 2 * c:
            continue                              # from +4 frames no block flies over her face
        pieces.append((k, i, pos, math.radians(spin[i] * (a - t0[i]))))
    pieces.sort(key=lambda p: p[0])
    for k, i, pos, ang in pieces:
        _piece(pen, C[i], B, pen.snap(pos[0]), pen.snap(pos[1]), k, ang, P["text"], 1.0)
    crng = np.random.default_rng([fx["seed"], fx["index"], 73, int(e["frame"])])
    for q in range(CONFETTI):
        ang0 = crng.uniform(0.0, 2.0 * math.pi)
        sp = crng.uniform(0.3, 1.3) * short
        lf = crng.uniform(0.5, 1.0)
        col = P[PA.ACCENTS[q % len(PA.ACCENTS)]]
        spin_ = crng.uniform(-12.0, 12.0)
        if u > lf:
            continue
        k = 1.0 / (1.0 - 0.8 * u)
        r = sp * u * k
        x = pen.snap(P0[0] + r * math.cos(ang0))
        y = pen.snap(P0[1] + r * math.sin(ang0) + 0.3 * short * u * u)
        pen.box(x, y, c * k, 0.5 * c * k, fill=col, ang=spin_ * u)
    return {"block": int(e["blocks"]), "cols": cols, "flags": flags}


def _clear_at(ffx, fx, j, e, g):
    """A firecracker's `clear` on frame `g`: (its point (x, y) px, its radius px), or None where the point is unseen."""
    try:
        (x, y), _ = ffx._point_of(f"{FX.point_key(fx)}c{j}", g)
    except (KeyError, IndexError, FileNotFoundError, ValueError):
        return None
    return (float(x), float(y)), e["clear"]["radius"] * ffx.size[0]


def stay_spots(fx, e, size, clear=None):
    """Where a firecracker's `stays` stamps land and stay: [(x, y) px, shape, colour slot, turn (radians), delay (s)],
    spread over the safe area, apart; stars in gold and hanamaru in turn. Kept clear: with `clear` ((x, y), radius px:
    its point where they land) no stamp reaches inside the radius, and between it and `soft` radii out they land half
    as dense (her head framed, not walled in); without it the frame's upper middle (STAY_FACE)."""
    w, h = size
    short = float(min(w, h))
    rng = np.random.default_rng([fx["seed"], fx["index"], 79, int(e["frame"])])
    out = []
    gap = 1.5 * STAY * short
    reach = (0.75 * STAY + 0.01) * short          # a landed stamp's reach from its middle, its pop, shadow and snap
    for _ in range(4000):
        if len(out) == e["stays"]:
            break
        x, y = rng.uniform(0.08, 0.84), rng.uniform(0.11, 0.74)
        keep = rng.uniform()
        if clear is None:
            f = STAY_FACE
            rx, ry = reach / w, reach / h
            if f[0] - rx < x < f[2] + rx and f[1] - ry < y < f[3] + ry:
                continue
        else:
            (cx, cy), r = clear
            d = math.hypot(x * w - cx, y * h - cy) - reach
            if d < r or (d < r * e["clear"]["soft"] and keep < 0.5):
                continue
        if any(math.hypot(x * w - p[0][0], y * h - p[0][1]) < gap for p in out):
            continue
        k = len(out)
        shape = "hanamaru" if k % 3 == 2 else "star"
        out.append(((x * w, y * h), shape, "love" if shape == "hanamaru" else "gold",
                    math.radians(rng.uniform(-20.0, 20.0)), rng.uniform(0.0, 0.08)))
    return out


def _round(a, b, c, r, depth=3):
    """The way from `a` to `b` bent round the circle (`c`, `r`): [a, waypoints ..., b], each leg clear of it."""
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    ab = b - a
    u = float(np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
    near = a + u * ab
    off = near - c
    if depth == 0 or np.hypot(*off) >= r:
        return [a, b]
    n = off if np.hypot(*off) > 1e-6 else np.array([-ab[1], ab[0]])
    wp = c + n / np.hypot(*n) * r * 1.15
    return _round(a, wp, c, r, depth - 1)[:-1] + _round(wp, b, c, r, depth - 1)


def _along(path, v):
    """The point `v` (0..1) of the way along a polyline by length."""
    legs = [float(np.hypot(*(q - p))) for p, q in zip(path, path[1:])]
    s = v * sum(legs)
    for i, L in enumerate(legs):
        if s <= L or i == len(legs) - 1:
            return path[i] + (path[i + 1] - path[i]) * (min(s / L, 1.0) if L > 0 else 1.0)
        s -= L
    return path[-1]


def _stays(fx, pen, P, e, a, size, land=None, now=None):
    """A firecracker's `stays` stamps `a` s after its `at`: each flies out of its point toward the lens and lands where
    it stays (stay_spots), popping as a stamp does, and is there to the span's end: over the incoming shot. With a
    `clear` point (`land`: where it is when they land, `now`: on this frame) a flight starts outside its radius, bends
    round it, and a stamp in the air is never so large that it reaches in."""
    w, h = size
    short = float(min(w, h))
    half = 0.6 * STAY * short                     # a stamp's reach from its middle at k = 1
    P0 = np.array([e["center"][0] * w, e["center"][1] * h])
    for (x, y), shape, col, ang, delay in stay_spots(fx, e, size, land):
        s = (a - delay) / STAY_FLY
        if s <= 0.0:
            continue
        if s < 1.0:
            v = TW.ease(s, "out")
            k = 0.35 + 0.65 * s + 1.4 * math.sin(math.pi * s)      # out toward the lens and back down onto the picture
            turn = ang + 3.0 * (1.0 - s)
            if now is None:
                px, py = P0 + (np.array([x, y]) - P0) * v
            else:
                c, r = np.array(now[0]), now[1]
                rr = r + half * 0.35                                # the smallest stamp still outside
                a0 = P0 if np.hypot(*(P0 - c)) >= rr * 1.15 else c + (P0 - c) / max(np.hypot(*(P0 - c)), 1e-6) * rr * 1.15
                px, py = _along(_round(a0, (x, y), c, rr * 1.15), v)
                k = max(min(k, (math.hypot(px - c[0], py - c[1]) - r - 2 * pen.c) / half), 0.35)
        else:
            g = min((s - 1.0) * STAY_FLY / 0.15, 1.0)              # the landing's pop
            px, py, turn = x, y, ang
            k = 1.0 + 0.25 * (1.0 - g) * math.cos(1.5 * math.pi * g)
            if now is not None:                   # she moved onto it: it ducks out of her way
                (cx, cy), r = now
                k = min(k, (math.hypot(px - cx, py - cy) - r - 2 * pen.c) / half)
                if k < 0.35:
                    continue
        art_shape(Xf(pen, pen.snap(px), pen.snap(py), STAY * short * k, turn), P, shape, P[col])


def _seam(ffx, fx, e):
    """A mixer's seam (x, y) px: its scene point seen on the frame it holds, or its frame fractions."""
    w, h = ffx.size
    if e["seam"]["mode"] == "frame":
        return e["seam"]["at"][0] * w, e["seam"]["at"][1] * h
    j = next(q for q, x in enumerate(fx["eraser"]) if x["at"] == e["at"] and x["mode"] == "mixer")
    (x, y), _ = ffx._point_of(f"{FX.point_key(fx)}e{j}", e["frame"] - 1)
    return x, y


def _mixer(fx, pen, P, e, u, size, fps):
    """The mixer, `u` of the way through: the held picture dragged into its seam in blocks of the grid, the nearest
    first: each block swirls round the seam and in, shrinking, its last places dragged behind it (a mosh's smear);
    the incoming shot where they were. The rest flags of the blocks."""
    w, h = size
    c = pen.c
    B, cols, rows, C = _blocks(e, size, c)
    S = np.array(e["seam_px"], float)
    rng = np.random.default_rng([fx["seed"], fx["index"], 83, int(e["frame"])])
    n = cols * rows
    rel = C - S
    d = np.hypot(*rel.T)
    th = np.arctan2(rel[:, 1], rel[:, 0])
    dur = e["dur"]
    grow = 0.8 * dur if e.get("grow") is None else min(e["grow"], dur)
    t0 = grow * d / max(d.max(), 1.0) + rng.uniform(0.0, 0.04 * dur, n)   # from the seam out: it starts small
    cl = e.get("clear_px")
    if cl is not None:                            # her face last
        t0 = np.where(np.hypot(*(C - np.array(cl[0])).T) < cl[1] + 0.75 * B, np.maximum(t0, grow), t0)
    go = 0.3 * dur
    a = u * dur + 1.0 / fps
    flags, pieces = [], []
    for i in range(n):
        if a <= t0[i]:
            flags.append(1)
            continue
        flags.append(0)
        for q in range(MIX_TRAIL, -1, -1):
            s = (a - t0[i]) / go - 0.12 * q
            if s < 0.0 or s >= 1.0:
                continue
            v = TW.ease(s, "out")                 # torn away at once, then slowing into the seam
            r, ang = d[i] * (1.0 - v), th[i] + MIX_SWIRL * v
            pieces.append((-q, i, S[0] + r * math.cos(ang), S[1] + r * math.sin(ang), 1.0 - 0.85 * v))
    pieces.sort(key=lambda p: (p[0], -p[4]))
    for _, i, x, y, k in pieces:
        _piece(pen, C[i], B, pen.snap(x), pen.snap(y), k, 0.0, None, 0.0)
    return {"block": int(e["blocks"]), "cols": cols, "flags": flags}


def _van(fx, pen, P, e, u, size, fps):
    """The moving van, `u` of the way through: the held picture pulled onto a toy lorry's back, which drives off
    (`dir`) with it; the incoming shot behind. No resting blocks: what it carries is all of it."""
    w, h = size
    c = pen.c
    k = 1.0 - (1.0 - VAN_SCALE) * TW.ease(min(u / 0.3, 1.0), "inout")
    sgn = -1.0 if e["dir"] == "left" else 1.0
    drive = TW.ease(TW.clamp01((u - 0.3) / 0.7), "in")
    cw, chh = w * k, h * k
    span = w + cw * 1.8
    x = pen.snap(0.5 * w + sgn * drive * span)
    y = pen.snap(0.5 * h - (1.0 - k) / (1.0 - VAN_SCALE) * 0.06 * h)
    bob = c * (1 if (int(u * 24) % 2) and drive > 0.0 else 0)
    y += bob
    x0, y0, x1, y1 = x - 0.5 * cw, y - 0.5 * chh, x + 0.5 * cw, y + 0.5 * chh
    wheel = (1.0 - k) / (1.0 - VAN_SCALE)
    T = P["text"]
    if wheel > 0.0:
        L = Xf(pen, x, y1, cw)
        cab = 0.5 + 0.17
        front = sgn
        for part in (L.shadowed(T), L):
            part.box(0.0, 0.035 * wheel, 0.55, 0.03 * wheel, fill=P["muted"], line=T)
            part.box(front * cab, -0.12 * wheel, 0.17, 0.16 * wheel, r=0.04, fill=P["pine"], line=T)
            part.box(front * (cab + 0.06), -0.18 * wheel, 0.07, 0.06 * wheel, fill=P["foam"], line=T)
            for wx in (-0.35, 0.3, front * cab):
                part.ell(wx, 0.08 * wheel, 0.09 * wheel, 0.09 * wheel, fill=T)
        for wx in (-0.35, 0.3, front * cab):
            L.ell(wx, 0.08 * wheel, 0.035 * wheel, 0.035 * wheel, fill=P["muted"])
    M = [[1.0 / k, 0.0, -x0 / k], [0.0, 1.0 / k, -y0 / k]]
    pen.mapped(5, M, (k, 0.0), 1.0, T, 1.0, (x0 - 2 * c, y0 - 2 * c, x1 + 2 * c, y1 + 2 * c), (0.0, 0.0, w, h))
    return None


def _chrome(fx, st, gs, pen, P, t, vin):
    """The program round the canvas: its panels, the bar, the tool buttons (the one in hand pressed in), the tray and
    its sticker chart, the swatches, the canvas's border with its dithered inner shade; popping or sliding in by `vin`."""
    lay = gs["lay"]
    w, h = lay["size"]
    c = pen.c
    T = P["text"]
    x0, y0, x1, y1 = lay["canvas"]
    z = PA.chrome_out(fx)
    slide = fx["chrome"]["leave" if z is not None and t >= z else "enter"] == "slide"
    off = 0.0 if not slide else (1.0 - min(vin, 1.0))
    pop = 1.0 if slide else max(vin, 0.0)
    if pop <= 0.02 and not slide:
        return
    dy_top, dy_bot = -off * (y0 + c), off * (h - y1)
    dx_left = -off * (x0 + c) if lay["side"] == "left" else 0.0
    sn = pen.snap
    back = dict(fill=P["overlay"], fill2=P["base"], pattern=3, k=1)
    pen.rect(0, sn(dy_top), w, sn(y0 + dy_top), **back)
    pen.rect(0, sn(y1 + dy_bot), w, h + sn(dy_bot), **back)
    pen.rect(sn(dx_left), y0, sn(x0 + dx_left), y1, **back)
    pen.rect(x1, y0, w, y1, **back)
    bx = lay["bar"]
    pen.rect(bx[0], bx[1] + sn(dy_top), bx[2], bx[3] + sn(dy_top) - c, fill=P["iris"], fill2=P["foam"],
             pattern=ROWS, k=2)
    pen.rect(bx[0], bx[3] + sn(dy_top) - c, bx[2], bx[3] + sn(dy_top), fill=T)
    for i, col in enumerate(("love", "gold", "pine")):
        r = 0.32 * (bx[3] - bx[1])
        pen.ell(sn(w - (i + 1) * 2.6 * r), sn(0.5 * (bx[1] + bx[3]) + dy_top), sn(r), sn(r), fill=P[col], line=T)
    # the canvas's border and its inner shade
    pen.rect(x0 - c, y0 - c, x1 + c, y1 + c, line=T, width=1.0)
    pen.rect(x0, y0, x1, y0 + 2 * c, fill=T, pattern=CHECKER)
    pen.rect(x0, y0 + 2 * c, x0 + 2 * c, y1, fill=T, pattern=CHECKER)
    # the tools
    tool = PA.in_force(gs["tools"], t)
    for i, (name, (a0, b0, a1, b1)) in enumerate(lay["tools"]):
        dx = dx_left if lay["side"] == "left" else 0.0
        dy = 0.0 if lay["side"] == "left" else off * (h - b0 + c)
        g = _pop_at(pop, i, len(lay["tools"]))
        if g <= 0.02:
            continue
        cx, cy = sn(0.5 * (a0 + a1) + dx), sn(0.5 * (b0 + b1) + dy)
        hw = sn(0.5 * (a1 - a0) * g)
        down = name == tool
        _button(pen, P, cx, cy, hw, down)
        o = c if down else 0.0
        art_icon(Xf(pen, cx + o, cy + o, 2.0 * hw * 0.92), P, name)
    # the tray and the chart
    tr = lay["tray"]
    dyt = sn(off * (h - tr[1] + c))
    pen.rect(tr[0], tr[1] + dyt, tr[2], tr[3] + dyt, fill=P["surface"], line=T)
    pen.rect(tr[0], tr[3] + dyt - 2 * c, tr[2], tr[3] + dyt, fill=P["muted"], pattern=CHECKER)
    if fx["chart"] is not None:
        _chart(fx, pen, P, lay, t, dyt, pop)
    # the swatches
    sp = lay["strip"]
    dys = sn(off * (h - sp[1] + c))
    pen.rect(sp[0], sp[1] + dys, sp[2], sp[3] + dys, fill=P["surface"], line=T)
    picked = _picked(fx, st, t)
    for i, (a0, b0, a1, b1) in enumerate(lay["swatches"]):
        g = _pop_at(pop, i, len(lay["swatches"]))
        if g <= 0.02:
            continue
        cx, cy = sn(0.5 * (a0 + a1)), sn(0.5 * (b0 + b1) + dys)
        hw, hh = sn(0.5 * (a1 - a0) * g), sn(0.5 * (b1 - b0) * g)
        lift = -c if i == picked else 0.0
        if i == picked:
            pen.box(cx, cy + lift, hw + 2 * c, hh + 2 * c, fill=P["gold"], fill2=P["surface"], pattern=CHECKER)
        pen.box(cx, cy + lift, hw, hh, fill=fx["swatches"][i], line=T)


def _pop_at(pop, i, n):
    """An element's own pop, the i-th of n popping a little after the one before."""
    if pop >= 1.0:
        return pop
    u = TW.clamp01((pop - 0.3 * i / max(n, 1)) / 0.7)
    return PA._pop(u)


def _button(pen, P, cx, cy, hw, down):
    """A chunky tool button: a `text` outline, its shade a dither inside it (bottom right when up; top left, pressed in,
    when the tool is in hand)."""
    c = pen.c
    T = P["text"]
    pen.box(cx + c, cy + c, hw, hw, fill=T, pattern=CHECKER, r=2 * c)
    pen.box(cx, cy, hw, hw, fill=P["overlay"] if down else P["surface"], line=T, r=2 * c)
    if down:
        pen.rect(cx - hw, cy - hw, cx + hw, cy - hw + 2 * c, fill=P["muted"], pattern=CHECKER)
        pen.rect(cx - hw, cy - hw, cx - hw + 2 * c, cy + hw, fill=P["muted"], pattern=CHECKER)
    else:
        pen.rect(cx - hw, cy + hw - 2 * c, cx + hw, cy + hw, fill=P["muted"], pattern=CHECKER)
        pen.rect(cx + hw - 2 * c, cy - hw, cx + hw, cy + hw, fill=P["muted"], pattern=CHECKER)


def _picked(fx, st, t):
    """The swatch picked at `t`: the last fill's colour or stamp's that is a swatch, else the first."""
    pick = 0
    for it in st["hist"]["items"]:
        if it["t"] > t:
            break
        col = PA.fill_colour(fx, it["j"]) if it["kind"] == "fill" else (
            fx["stamps"]["color"][it["j"] % len(fx["stamps"]["color"])] if fx["stamps"].get("color") else None)
        i = None if col is None else PA.swatch_of(fx, col)
        pick = pick if i is None else i
    return pick


def _chart(fx, pen, P, lay, t, dy, pop):
    """The sticker chart: a row of empty outlines in the tray, one filled ON each of its times with a stamp's pop and a
    burst of sparkles."""
    ch = fx["chart"]
    side = lay["slot"]
    for i, (x, y) in enumerate(lay["slots"]):
        g = _pop_at(pop, i, len(lay["slots"]))
        if g <= 0.02:
            continue
        y = y + dy
        xf = Xf(pen, x, y, side * g)
        landed = i < len(ch["times"]) and t >= ch["times"][i] - 0.05
        if not landed:
            for p in PA.outline(ch["shape"]) if ch["shape"] != "hanamaru" else []:
                xf.poly(p, line=P["muted"])
            continue
        u = (t - (ch["times"][i] - 0.05)) / 0.3
        k = 0.4 + 0.6 * PA._pop(u)
        art_shape(Xf(pen, x, y, side * g * k), P, ch["shape"], ch["color"])
        age = t - ch["times"][i]
        if 0.0 <= age < PA.SPARKLE:
            for q in range(6):
                a = 2.0 * math.pi * q / 6 + 0.4 * i
                r = side * (0.55 + 0.6 * TW.ease(age / PA.SPARKLE, "out"))
                col = P[PA.ACCENTS[(q + i) % len(PA.ACCENTS)]]
                sx, sy = pen.snap(x + r * math.cos(a)), pen.snap(y + r * math.sin(a))
                pen.box(sx, sy, pen.c, pen.c, fill=col, opa=1.0 - age / PA.SPARKLE)


def _glove(fx, gs, pen, P, t):
    """The glove at clip second `t`, gliding and clicking, in whole canvas pixels, the tool in hand in its fist."""
    lay = gs["lay"]
    w, h = lay["size"]
    pos = _glide(gs, t, fx["cursor"]["travel"])
    if pos is None:
        return
    tool = PA.in_force(gs["tools"], t)
    press = max(PA.press(gs["clicks"], t), 0.0)
    L = fx["cursor"]["size"] / 0.1 * GLOVE * min(w, h)
    tip = HELD.get(tool, (0.0, 0.0))
    ang = -0.3
    cs, sn = math.cos(ang), math.sin(ang)
    ox = L * (tip[0] * cs - tip[1] * sn)
    oy = L * (tip[0] * sn + tip[1] * cs)
    x = pen.snap(pos[0] - ox)
    y = pen.snap(pos[1] - oy + press * pen.c)
    xf = Xf(pen, x, y, L, ang)
    art_glove(xf, P, press, tool)
