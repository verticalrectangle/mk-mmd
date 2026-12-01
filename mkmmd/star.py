"""Stars with rays on the finished pictures (docs/design.md: Frame effects, Fuses and stars): the picture work of the
`[[fx]]` kind `star` that mkmmd.core.star checks and times. StarFx is the part of mkmmd.framefx.FrameFx that draws it:
the core, the glow and the four rays worked out per pixel in a box round the star (the whole frame once it has grown
past it), each ray's red, green and blue planes a little apart in width and length so its edges split into colours,
all of it light added to the picture, burning to white where it is brighter than white (mkmmd.lasers.burn), kept off
a figure by a mask. Images are float RGB in display space (0..1), (h, w, 3)."""
import math

import numpy as np

from .core import framefx as FX
from .core import star as SR
from .lasers import burn

PLANES = ((1.0, 0.07), (0.0, 0.0), (-0.75, -0.06))   # per colour plane: (its width's share of `fringe`, its length's)
CORE_HOT = 3.0               # the core's light at its middle (it burns white)
HALO = 0.22                  # the long soft tail of the glow, as a share of its light
HALO_REACH = 10.0            # glows: the box the star is worked out in reaches this far, its halo fading to nothing there
TAPER = 0.75                 # a ray narrows by this share of its width toward its tip


def ray_light(X, Y, d, length, width, fringe):
    """(h, w, 3) float32: one ray from the origin of the pixel offsets X, Y (px, y down) along the unit `d`, `length`
    and `width` px (a Gaussian across it, tapering, fading toward its tip), its colour planes `fringe` apart."""
    along = X * np.float32(d[0]) + Y * np.float32(d[1])
    across = np.abs(X * np.float32(-d[1]) + Y * np.float32(d[0]))
    out = np.zeros(X.shape + (3,), np.float32)
    for c, (wk, lk) in enumerate(PLANES):
        L = np.float32(max(length * (1.0 + fringe * lk), 1.0))
        u = np.clip(along / L, 0.0, 1.0)
        wide = np.float32(max(width * (1.0 + fringe * wk), 0.5)) * (np.float32(1.0) - np.float32(TAPER) * u)
        fall = (np.float32(1.0) - u) ** np.float32(1.6) / (np.float32(1.0) + np.float32(2.0) * u)
        on = (along > 0) & (along < L)
        out[..., c] = np.where(on, fall * np.exp(np.float32(-0.5) * (across / wide) ** 2), 0.0)
    return out


def star_light(size, c, length, long, angle, width, core, glow, color, fringe, light, rays):
    """(h, w, 3) float32 over a picture of `size` (w, h): a star at `c` (px) whose side rays are `length` px (the
    lower `long` times), turned `angle` degrees counter-clockwise, rays `width` px wide at the core, a core of radius
    `core` px, a glow of `glow` px, in `color` (rgb), its planes `fringe` apart, its light `light` and each ray's length
    a factor of `rays`."""
    w, h = int(size[0]), int(size[1])
    reach = max(length * max(long, 1.0) * max(rays) * 1.1, HALO_REACH * glow, 3.0 * core, 4.0)
    x0, x1 = int(max(0, math.floor(c[0] - reach))), int(min(w, math.ceil(c[0] + reach) + 1))
    y0, y1 = int(max(0, math.floor(c[1] - reach))), int(min(h, math.ceil(c[1] + reach) + 1))
    out = np.zeros((h, w, 3), np.float32)
    if x1 <= x0 or y1 <= y0:
        return out
    X = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(c[0])
    Y = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(c[1])
    X, Y = np.broadcast_to(X, (y1 - y0, x1 - x0)), np.broadcast_to(Y, (y1 - y0, x1 - x0))
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    box = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    for k, (dx, dy) in enumerate(SR.RAYS):
        d = (dx * ca + dy * sa, -dx * sa + dy * ca)
        ln = length * (long if k == 2 else 1.0) * rays[k]
        box += ray_light(X, Y, d, ln, width, fringe)
    d2 = X * X + Y * Y
    col = np.asarray(color, np.float32)
    box *= col
    if core > 0:
        box += (np.float32(CORE_HOT) * np.exp(-d2 / np.float32(core * core)))[..., None] * (np.float32(0.5) + 0.5 * col)
    if glow > 0:
        fade = np.clip(np.float32(1.0) - d2 / np.float32(reach * reach), 0.0, 1.0) ** 2   # nothing left at the box's edge
        g = (np.exp(-d2 / np.float32(glow * glow)) + np.float32(HALO) / (np.float32(1.0) + d2 / np.float32(
            (2.5 * glow) ** 2))) * fade
        box += (np.float32(0.55) * g)[..., None] * col
    out[y0:y1, x0:x1] = box * np.float32(light)
    return out


class StarFx:
    """The stars' part of mkmmd.framefx.FrameFx (a mixin: it uses FrameFx's size, px, fps, frame0, _t, _at,
    _hit_times and _masked)."""

    def star_at(self, fx, frame):
        """(centre px, side ray length px, light, [ray factors]) of a star on `frame`, its hits paced as they come
        (each acting from its frame on)."""
        t = self._t(frame)
        hits = [(FX.frame_of(x, self.fps, self.frame0) - self.frame0) / self.fps for x in self._hit_times(fx)]
        s, light, rays = SR.state(fx, t, hits)
        c, _ = self._at(fx, frame)
        return c, s * self.size[1], light, rays

    def _star(self, fx, frame, img):
        t = self._t(frame)
        strength = float(max(FX.strength(fx, t), 0.0))
        if strength <= 0.0:
            return img
        c, L, light, rays = self.star_at(fx, frame)
        lit = star_light(self.size, c, L, fx["long"], fx["angle"], max(fx["width"] * L, 1.2 * self.px),
                         fx["core"] * L, fx["glow"] * L, fx["color"], fx["fringe"], light * strength, rays)
        region = self._masked(fx, frame)
        if region is not None:
            lit *= region[..., None]
        return np.clip(burn(img + lit), 0.0, 1.0).astype(np.float32)
