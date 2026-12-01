"""Stars with rays, bpy-free (docs/design.md: Frame effects, Fuses and stars): `[[fx]] kind = "star"` checked and timed.
The picture work is mkmmd/star.py.

A star as a lens draws a bright point: a white-hot core in a soft glow and four rays (diffraction spikes), the lower one
`long` times the others' length, each ray's edges split into colour fringes (its red plane a little wider and longer,
its blue narrower and shorter), at a point of the frame or of the scene (projected through the camera of the shot in
the cut on every frame, so it stays where it is in the world). Its `size` is keyed (the side rays' length in frame
heights: a star growing to fill the frame), it twinkles slowly (its light and each ray's length wandering, each on its
own), and it pulses ON times (`times`, or a `lane` of the [audio] hits file): its light swells to its peak on each and
dies away. Drawn on every frame, as light added to the picture. The picture bending round it is the `lens` effect: an
entry of its own with the same `center`, before this one.
"""
import math

import numpy as np

KINDS = ("star",)
KEYS = {"star": {"center", "size", "long", "angle", "width", "core", "glow", "color", "fringe", "twinkle", "rate",
                 "gain", "attack", "decay", "times", "lane", "min_db", "every", "seed", "mask", "objects"}}
DEFAULTS = {"star": {"center": [0.5, 0.3], "size": 0.12, "long": 2.0, "angle": 0.0, "width": 0.035, "core": 0.06,
                     "glow": 0.3, "color": "#ffffff", "fringe": 0.8, "twinkle": 0.12, "rate": 0.7, "gain": 0.6,
                     "attack": 0.06, "decay": 0.45, "seed": 1, "mask": None, "min_db": None, "every": 1}}
RAYS = ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))     # up, right, down (the long one), left: screen, y down
SWELL = 0.35                 # a pulse grows the star by this share of its `gain`


def _fx():
    from . import framefx as FX          # framefx imports this module: its helpers are there by the time this runs
    return FX


def normalize(spec, out, palette, what):
    """A star entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    out["center"] = FX._center(out["center"], f"{what} center")
    out["size"] = FX._keys(out["size"], f"{what} size")
    if any(v <= 0 for _, v in out["size"]):
        raise FX.FxError(f"{what}: size is the side rays' length in frame heights, above 0")
    out["long"] = FX._num(out["long"], f"{what} long", 0.1, 10.0)
    out["angle"] = FX._num(out["angle"], f"{what} angle", -360.0, 360.0)
    out["width"] = FX._num(out["width"], f"{what} width", 0.001, 0.5)
    out["core"] = FX._num(out["core"], f"{what} core", 0.0, 2.0)
    out["glow"] = FX._num(out["glow"], f"{what} glow", 0.0, 5.0)
    out["color"] = FX._colour(out["color"], palette, f"{what} color")
    out["fringe"] = FX._num(out["fringe"], f"{what} fringe", 0.0, 3.0)
    out["twinkle"] = FX._num(out["twinkle"], f"{what} twinkle", 0.0, 1.0)
    out["rate"] = FX._num(out["rate"], f"{what} rate", 0.0, 20.0)
    out["gain"] = FX._num(out["gain"], f"{what} gain", 0.0, 8.0)
    out["attack"] = FX._num(out["attack"], f"{what} attack", 0.0, 5.0)
    out["decay"] = FX._num(out["decay"], f"{what} decay", 1e-3, 30.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", lo=0, integer=True)
    FX._mask(spec, out, what)
    FX._hits(spec, out, what, required=False)


def size(fx, t):
    """The side rays' length (frame heights) at clip second `t`: linear between the `size` keys, held outside them."""
    return _fx().strength({"strength": fx["size"]}, t)


def pulse(fx, t, hits):
    """0..1: the pulse at `t` from its hits (clip seconds): rising over `attack` to its peak ON each, dying as
    exp(-age / decay) after; the strongest counts."""
    best = 0.0
    for h in hits:
        if h - fx["attack"] <= t < h:
            u = (t - h + fx["attack"]) / max(fx["attack"], 1e-6)
            best = max(best, u * u * (3.0 - 2.0 * u))
        elif t >= h:
            best = max(best, math.exp(-(t - h) / fx["decay"]))
    return best


def _noise(seed, k, x):
    """Smooth value noise -1..1 of `x` (cosine between seeded values at whole numbers), stream `k`."""
    i = math.floor(x)
    u = x - i
    a = float(np.random.default_rng([int(seed), k, int(i) + 100000]).uniform(-1.0, 1.0))
    b = float(np.random.default_rng([int(seed), k, int(i) + 100001]).uniform(-1.0, 1.0))
    w = 0.5 - 0.5 * math.cos(math.pi * u)
    return a + (b - a) * w


def twinkle(fx, t):
    """(light, [ray lengths x4]): the twinkle's factors at `t`: the light 1 +- twinkle, each ray 1 +- twinkle / 2, each
    wandering on its own, `rate` times a second."""
    x = fx["rate"] * t
    light = 1.0 + fx["twinkle"] * _noise(fx["seed"], 0, x)
    rays = [1.0 + 0.5 * fx["twinkle"] * _noise(fx["seed"], k + 1, 1.3 * x + 7.0 * k) for k in range(4)]
    return light, rays


def state(fx, t, hits):
    """(size frame heights, light, [ray length factors]) of the star at `t`: its keyed size swelled by a pulse, its
    light by the pulse and the twinkle."""
    p = pulse(fx, t, hits)
    light, rays = twinkle(fx, t)
    return size(fx, t) * (1.0 + SWELL * fx["gain"] * p), light * (1.0 + fx["gain"] * p), rays
