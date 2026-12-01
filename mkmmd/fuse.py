"""Fuses on the finished pictures (docs/design.md: Frame effects, Fuses and stars): the picture work of the `[[fx]]` kind
`fuse` that mkmmd.core.fuse checks and times. FuseFx is the part of mkmmd.framefx.FrameFx that draws it: each leg's
thread as the frame shows it (its points projected through the shot's camera, the part behind the camera cut off where
it passes the camera; for a fuse in a sheet's live sticker, through the sticker's plate and laid where the sheet lays the
sticker), the lit part of it from where the ember set off to where it is, as wide as the thread is seen there and never
under `width`, hot `core` behind the ember and cooling to `color`, a glow round it, the ember (a white-hot point in a
`core` glow, flickering), its sparks and the flare where it arrives.

The light is painted over the picture: each part covers as much of the picture as it is strong and lays its own colour
there (the glow under the lit line, the embers and the flares over it), so the lit thread is its colour on cream paper
and on the night alike, never washed out to a pale tint on a light ground; only the white heat (the hot stretch's middle,
the embers' middles) is light screened over it, which shows on a dark ground. Kept off a figure by a mask. Images are
float RGB in display space (0..1), (h, w, 3)."""
import json
import math
from collections import OrderedDict

import cv2
import numpy as np

from . import matte as M
from .core import framefx as FX
from .core import fuse as FU
from .core import transition as TR
from .lasers import burn

SHIFT = 4                    # fixed-point bits of a line's ends (sub-pixel lines)
NEAR = 0.02                  # m: a thread point nearer the camera's plane than this is behind it
GLOW_PEAK = 0.45             # how much of the picture the glow covers beside a lit line `width` wide
LINES = 96                   # projected threads kept (a leg on a frame)
GRAVITY = 0.9                # frame heights a second squared that pull a spark down
WHITE = 0.6                  # the white heat down the middle of the hot stretch
EMBER_WIDE = 1.0             # the ember's radius at least the lit line's width there (a near thread's ember swells too)


def homogeneous(c, p, d):
    """(q, d): a projected point `p` (px) at depth `d` (m) as (p - c) d: the camera-space point up to the focal length,
    `c` the frame's middle (the lens's axis)."""
    return (np.asarray(p, float) - c) * d, float(d)


def between(c, a, b, s):
    """The screen point (px) and depth at the share `s` of the way from scene point a to scene point b (each (p px,
    depth)), perspective-correct: the projection of the point that share along the straight piece of thread."""
    qa, da = homogeneous(c, *a)
    qb, db = homogeneous(c, *b)
    d = da + s * (db - da)
    q = qa + s * (qb - qa)
    return c + q / max(d, 1e-6), d


def runs(P, D, us, c):
    """The thread as the frame shows it: [(points px (m, 2), depths (m,), shares of the run (m,))], one for each stretch
    of points in front of the camera (D > NEAR). A stretch that passes the camera ends where it reaches the camera's plane
    (NEAR), seen far off toward that side: a line in a picture runs off to infinity there."""
    out, cur = [], None
    n = len(P)
    for k in range(n):
        front = D[k] > NEAR
        if front:
            if cur is None:
                cur = ([], [], [])
                if k > 0:                                           # coming out from behind the camera
                    s = (NEAR - D[k - 1]) / (D[k] - D[k - 1])
                    p, d = between(c, (P[k - 1], D[k - 1]), (P[k], D[k]), min(max(s, 0.0), 1.0) + 1e-4)
                    cur[0].append(p)
                    cur[1].append(d)
                    cur[2].append(us[k - 1] + s * (us[k] - us[k - 1]))
            cur[0].append(np.asarray(P[k], float))
            cur[1].append(float(D[k]))
            cur[2].append(float(us[k]))
        elif cur is not None:                                       # going behind the camera
            s = (D[k - 1] - NEAR) / (D[k - 1] - D[k])
            p, d = between(c, (P[k - 1], D[k - 1]), (P[k], D[k]), min(max(s, 0.0), 1.0) - 1e-4)
            cur[0].append(p)
            cur[1].append(d)
            cur[2].append(us[k - 1] + s * (us[k] - us[k - 1]))
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return [(np.asarray(a, float), np.asarray(b, float), np.asarray(u, float)) for a, b, u in out if len(a) >= 2]


def where(run, c, u):
    """(px, index of the piece) of the share `u` of the way along a run (perspective-correct), or None outside it."""
    P, D, us = run[:3]
    if u < us[0] - 1e-9 or u > us[-1] + 1e-9:
        return None
    k = int(np.clip(np.searchsorted(us, u, side="right") - 1, 0, len(us) - 2))
    du = us[k + 1] - us[k]
    s = 0.0 if du <= 1e-12 else (u - us[k]) / du
    p, _ = between(c, (P[k], D[k]), (P[k + 1], D[k + 1]), s)
    return p, k


def clip_segment(p, q, box):
    """The part of the segment p .. q (px) inside `box` (x0, y0, x1, y1), or None (Liang-Barsky)."""
    x0, y0, x1, y1 = box
    dx, dy = q[0] - p[0], q[1] - p[1]
    u0, u1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0.0:
            if qk < 0.0:
                return None
            continue
        r = qk / pk
        if pk < 0.0:
            u0 = max(u0, r)
        else:
            u1 = min(u1, r)
    if u0 > u1:
        return None
    return (p[0] + u0 * dx, p[1] + u0 * dy), (p[0] + u1 * dx, p[1] + u1 * dy)


def segment(p, q, value, thick, box):
    """The cv2.line call that draws the segment p .. q (px) at `value` (0..255), `thick` px wide, antialiased, clipped
    to `box` first (a line toward a point far off the frame): (ax, ay, bx, by) in fixed point (SHIFT bits), the byte,
    the thickness; None when it draws nothing (clipped away, or no light)."""
    seg = clip_segment((float(p[0]), float(p[1])), (float(q[0]), float(q[1])), box)
    if seg is None or value <= 0:
        return None
    k = float(1 << SHIFT)
    (ax, ay), (bx, by) = seg
    return (int(round(ax * k)), int(round(ay * k)), int(round(bx * k)), int(round(by * k)), int(min(255, round(value))),
            max(1, int(round(thick))))


def mask(size, segments):
    """(h, w) uint8: `segments` (segment's) drawn in order on a mask of `size` (w, h)."""
    m = np.zeros((size[1], size[0]), np.uint8)
    for ax, ay, bx, by, v, thick in segments:
        cv2.line(m, (ax, ay), (bx, by), v, thick, cv2.LINE_AA, SHIFT)
    return m


def blob(size, at, radius, falloff="gauss"):
    """(h, w) float32: a round light at `at` (px) of `radius` px: a Gaussian (`gauss`) or a long soft tail
    (`soft`: 1 / (1 + (d / r)^2))."""
    w, h = size
    xs = np.arange(w, dtype=np.float32) - np.float32(at[0])
    ys = np.arange(h, dtype=np.float32) - np.float32(at[1])
    d2 = ys[:, None] ** 2 + xs[None, :] ** 2
    r2 = blob_r2(radius)
    if falloff == "gauss":
        return np.exp(-d2 / r2)
    return np.float32(1.0) / (np.float32(1.0) + d2 / r2)


def blob_r2(radius):
    """float32: blob's r² of a light of `radius` px."""
    return np.float32(max(radius, 1e-3) ** 2)


def glow_gain(sigma, least):
    """float32: how fast the glow saturates on a cover blurred by `sigma` px beside a lit line `least` px wide (it
    covers GLOW_PEAK of the picture beside a line that wide)."""
    return np.float32(-math.log(1.0 - GLOW_PEAK) * math.sqrt(2.0 * math.pi) * sigma / least)


def over(paint, cover, top, top_cover):
    """(paint, cover) of the premultiplied layer (`top` (h, w, 3), `top_cover` (h, w)) laid over (`paint`, `cover`)."""
    keep = np.float32(1.0) - top_cover
    return top + paint * keep[..., None], top_cover + cover * keep


def apply(A, P):
    """(n, 2): the points `P` (n, 2) through the 2 x 3 affine map `A`."""
    A = np.asarray(A, float)
    return np.asarray(P, float) @ A[:, :2].T + A[:, 2]


class FuseFx:
    """The fuses' part of mkmmd.framefx.FrameFx (a mixin: it uses FrameFx's size, px, fps, frame0, paths, fxs, _t,
    _point_of and _masked, and for a fuse in a sheet's sticker SheetFx's _sheet_state, _figure_map and desk)."""

    def _fuse_init(self):
        self._fuse_lines = OrderedDict()

    def _fuse_point(self, key, frame):
        """(px, depth m, frame heights a metre there) of a projected thread point: its point layer read whole where the
        frames are on disk (mk post), else (mk look) as the effects read their points, in front of the camera."""
        if getattr(self, "paths", None) is not None:
            path = self.paths.src / TR.point_rel(key, frame)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return np.asarray(M.frac_to_px(data["p"], self.size), float), float(data["depth"]), float(data["m"])
            except (OSError, ValueError, KeyError):
                raise FileNotFoundError(f"{path}: layer missing or unreadable (mk render makes it)") from None
        p, m = self._point_of(key, frame)
        return np.asarray(p, float), 1.0, float(m or 0.0)

    def fuse_place(self, fx, frame):
        """The 2 x 3 map that lays the threads a fuse sees on the frame on `frame`, or None (the shot in the cut: as they
        are). A fuse in a sheet's live sticker (`sheet`) sees them through the sticker's plate, and they go where the sheet
        lays its figure then (its placement, keys and slap) after the desk's drift, as a thread tied to it is carried."""
        name = fx.get("sheet")
        if name is None:
            return None
        sheet = next((s for s in self.fxs if s["kind"] == "sheet" and s.get("name") == name), None)
        if sheet is None:
            raise FX.FxError(f"fx {fx['index']} (fuse): sheet = {name!r}: this output has no sheet of that name")
        M_, _ = self._figure_map(sheet, frame, self._sheet_state(sheet))
        return FX.compose(self.desk(sheet, self._t(frame)), M_)

    def fuse_runs(self, fx, j, frame):
        """(runs, the lens's middle px, scale) of leg `j`'s thread on `frame` as the frame shows it: its visible runs
        (mkmmd.fuse.runs, in the order the ember runs along it), each with the thread's own width px at its points
        (`girth` seen at their depth: (points, depths, shares, widths)); the lens's middle and the scale the sheet lays a
        sticker's thread at (1 for the shot in the cut)."""
        key = (fx["index"], j, int(frame))
        if key in self._fuse_lines:
            self._fuse_lines.move_to_end(key)
            return self._fuse_lines[key]
        leg = fx["legs"][j]
        n = leg["points"]
        got = [self._fuse_point(FU.point_key(fx, j, k), frame) for k in range(n)]
        P = np.array([g[0] for g in got])
        D = np.array([g[1] for g in got])
        near = [g[2] * g[1] for g in got if g[1] > NEAR and g[2] > 0]
        unit = float(np.median(near)) if near else 0.0               # frame heights a metre at 1 m: m d is the lens's
        us = np.linspace(0.0, 1.0, n)
        if leg["back"]:
            P, D = P[::-1], D[::-1]
        c = np.array([0.5 * self.size[0] - 0.5, 0.5 * self.size[1] - 0.5])
        out = runs(P, D, us, c)
        A = self.fuse_place(fx, frame)
        scale = 1.0
        if A is not None:
            out = [(apply(A, Q), d, u) for Q, d, u in out]
            c = apply(A, c[None])[0]
            scale = math.sqrt(abs(A[0][0] * A[1][1] - A[0][1] * A[1][0]))
        girth = leg["girth"] * unit * self.size[1] * scale
        out = [(Q, d, u, girth / np.maximum(d, NEAR)) for Q, d, u in out]
        res = (out, c, scale)
        self._fuse_lines[key] = res
        while len(self._fuse_lines) > LINES:
            self._fuse_lines.popitem(last=False)
        return res

    def fuse_ember(self, fx, j, frame):
        """The px of leg `j`'s ember on `frame` (where the frame shows it), or None (not burning, or out of sight)."""
        leg = fx["legs"][j]
        t = self._t(frame)
        if not FU.burning(leg, t):
            return None
        u = FU.at(leg, t)
        out, c, _ = self.fuse_runs(fx, j, frame)
        for run in out:
            got = where(run, c, u)
            if got is not None:
                return got[0]
        return None

    def fuse_marks(self, fx, frame):
        """What the fuse on `frame` draws, worked out as numbers: (lines, embers, flares, scale). `lines`: the segments
        (mkmmd.fuse.segment's, in the order they are drawn) of the cool line, the hot line and the white heat down the
        hot stretch; `embers`: each burning leg's [(leg, px, radius px, strength)] (never thinner than the thread it burns
        along, flickering, breathing); `flares`: each arrival's [(px, radius px, strength)]; `scale`: the scale the
        sheet lays a sticker's threads at (1 for the shot in the cut)."""
        w, h = self.size
        px = self.px
        t = self._t(frame)
        box = (-4.0 * w, -4.0 * h, 5.0 * w, 5.0 * h)
        cool, hotm, whitem = [], [], []
        embers, flares = [], []
        scale = 1.0
        for j, leg in enumerate(fx["legs"]):
            e = FU.at(leg, t)
            if e is None:
                continue
            lo = leg["span"][0]
            out, c, scale = self.fuse_runs(fx, j, frame)
            least = fx["width"] * px * scale
            for run in out:
                us, wide = run[2], run[3]
                for k in range(len(us) - 1):
                    a, b = max(us[k], lo), min(us[k + 1], e)
                    if b <= a + 1e-9:
                        continue
                    pa, _ = where(run, c, a)
                    pb, _ = where(run, c, b)
                    ha, la = FU.heat(fx, leg, a, t)
                    hb, lb = FU.heat(fx, leg, b, t)
                    hot, lit = 0.5 * (ha + hb), 0.5 * (la + lb)
                    thick = max(least, 0.5 * float(wide[k] + wide[k + 1]))
                    for m, v, th in ((cool, 255.0 * lit * (1.0 - hot), thick), (hotm, 255.0 * lit * hot, thick),
                                     (whitem, 255.0 * hot * hot, max(1.0, 0.45 * thick))):
                        s = segment(pa, pb, v, th, box)
                        if s is not None:
                            m.append(s)
            if FU.burning(leg, t):
                u = FU.at(leg, t)
                for run in out:
                    got = where(run, c, u)
                    if got is not None:                             # where the frame shows it, and the thread's width
                        k = got[1]
                        embers.append((j, got[0], FU.breath(fx, leg, t), 0.5 * float(run[3][k] + run[3][k + 1])))
                        break
            fl = FU.arrival(fx, leg, t)
            if fl > 0.0:
                end = None
                for run in out:
                    got = where(run, c, leg["span"][1])
                    if got is not None:
                        end = got[0]
                if end is not None:
                    flares.append((end, fl, (t - leg["t"][1]) / FU.FLASH))
        r0 = fx["ember"] * px * scale
        embers = [(j, p, max(r0, EMBER_WIDE * wide), (0.82 + 0.36 * flicker(fx, j, frame)) * br)
                  for j, p, br, wide in embers]
        flares = [(p, r0 * (2.5 + 5.0 * age), fl) for p, fl, age in flares]
        return (cool, hotm, whitem), embers, flares, scale

    def fuse_light(self, fx, frame):
        """(paint (h, w, 3), cover (h, w), heat (h, w, 3)) float32: the fuse on `frame` at full strength (fuse_marks
        drawn). Paint: the lit threads over their glow, the embers, their sparks and the flares where they arrive,
        premultiplied by how much of the picture each covers; heat: the white of the hot stretch's middle and of the
        embers, light to screen over it."""
        lines, embers, flares, scale = self.fuse_marks(fx, frame)
        cool, hotm, whitem = (mask(self.size, s) for s in lines)
        px = self.px
        col, core = np.asarray(fx["color"], np.float32), np.asarray(fx["core"], np.float32)
        f32 = np.float32(1.0 / 255.0)
        ca, ha = cool.astype(np.float32) * f32, hotm.astype(np.float32) * f32
        cover = np.minimum(ca + ha, np.float32(1.0))
        paint = ca[..., None] * col + ha[..., None] * core
        heat = np.repeat((whitem.astype(np.float32) * np.float32(f32 * WHITE))[..., None], 3, axis=2)
        least = max(fx["width"] * px * scale, 1.0)
        if fx["glow"] > 0 and cover.any():
            sg = fx["glow"] * px * scale
            bc = cv2.GaussianBlur(cover, (0, 0), sg)
            gc = np.float32(1.0) - np.exp(-bc * glow_gain(sg, least))   # saturating: a near, wide thread's is no wider
            gp = cv2.GaussianBlur(paint, (0, 0), sg) * (gc / np.maximum(bc, np.float32(1e-6)))[..., None]
            paint, cover = over(gp, gc, paint, cover)               # the lit line over its glow
        for j, p, r, k in embers:
            b1 = blob(self.size, p, r) * np.float32(min(1.0, 1.1 * k))
            paint, cover = over(paint, cover, b1[..., None] * core, b1)
            heat += blob(self.size, p, 0.45 * r)[..., None] * np.float32(2.2 * k) * (np.float32(0.5) * core + 0.5)
            heat += blob(self.size, p, 2.6 * r, "soft")[..., None] * np.float32(0.28 * k) * core
            if fx["sparks"] > 0:
                sp = self._fuse_sparks(fx, j, frame)
                if sp is not None:
                    paint, cover = over(paint, cover, sp[..., None] * core, sp)
                    heat += sp[..., None] * np.float32(0.4)
        for p, rr, fl in flares:
            b1 = blob(self.size, p, rr) * np.float32(min(1.0, 1.4 * fl))
            paint, cover = over(paint, cover, b1[..., None] * core, b1)
            heat += blob(self.size, p, 3.0 * rr, "soft")[..., None] * np.float32(0.25 * fl) * core
        return paint, cover, heat

    def fuse_sparks(self, fx, j, frame):
        """The segments (mkmmd.fuse.segment's, in the order they are drawn) of leg `j`'s sparks on `frame`, each a short
        streak from where it was a frame before to where it is, thrown from where the ember was on its spawn frame,
        falling, fading."""
        w, h = self.size
        box = (-10.0, -10.0, w + 10.0, h + 10.0)
        hh = float(h)
        out = []
        for g, vx, vy, life, bright in FU.sparks(fx, j, frame, self.fps, self.frame0):
            if g < fx["f0"]:                                         # its points are drawn on the span's frames only
                continue
            try:
                p0 = self.fuse_ember(fx, j, g)
            except FileNotFoundError:                               # a frame before a partial render's first
                continue
            if p0 is None:
                continue
            age = (frame - g) / self.fps
            a0 = max(age - 1.0 / self.fps, 0.0)

            def pos(a):
                return (p0[0] + vx * a * hh, p0[1] + (vy * a + 0.5 * GRAVITY * a * a) * hh)
            fade = (1.0 - age / life) ** 2
            s = segment(pos(a0), pos(age), 255.0 * bright * fade, max(1.0, 1.6 * self.px), box)
            if s is not None:
                out.append(s)
        return out

    def _fuse_sparks(self, fx, j, frame):
        """(h, w) float32 or None: the sparks of leg `j` on `frame` (fuse_sparks) drawn."""
        m = mask(self.size, self.fuse_sparks(fx, j, frame))
        if not m.any():
            return None
        return m.astype(np.float32) * np.float32(1.0 / 255.0)

    def _fuse(self, fx, frame, img):
        t = self._t(frame)
        s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
        if s <= 0.0 or all(FU.at(leg, t) is None for leg in fx["legs"]):
            return img
        paint, cover, heat = self.fuse_light(fx, frame)
        k = np.float32(s)
        region = self._masked(fx, frame)
        if region is not None:
            k = region.astype(np.float32) * k
        k = np.broadcast_to(np.asarray(k, np.float32), cover.shape)
        cover = cover * k
        out = img * (np.float32(1.0) - cover)[..., None] + paint * k[..., None]
        heat = np.clip(burn(heat * k[..., None]), 0.0, 1.0)
        return np.clip(1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * (1.0 - heat), 0.0, 1.0).astype(np.float32)


def flicker(fx, j, frame):
    """0..1: the ember's flicker on `frame`, smooth over a few frames (seeded by the entry and the leg)."""
    def r(g):
        return float(np.random.default_rng([int(fx["seed"]), int(fx["index"]), j, int(g)]).uniform())
    g0 = frame // 3
    u = (frame % 3) / 3.0
    return (1.0 - u) * r(g0) + u * r(g0 + 1)
