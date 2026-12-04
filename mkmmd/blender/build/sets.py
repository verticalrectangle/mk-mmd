"""sets: place [[set]] entries (library set builders, mkmmd.blender.library.sets).

[[set]] keys: name, kind (builder name), at [x, y, z], yaw (deg), plus the builder's own keys. The project's palette
comes from [look] palette (default rose-pine-moon) and [look.slots] overrides (ctx.palette). Each set is a part
(`sc.part("set", ...)`): its maker, mkmmd.blender.scn_ext_parts.make_set (the library's builder, Blender's), runs when
the part is made."""
import math

import numpy as np

from ... import scn
from ...core import exact
from ...core.path import Path
from ...scn import xf
from . import BuildError


def samples_per_seg(points, step=2.0):
    """Catmull-Rom samples per control segment so the longest segment is sampled every `step` metres or closer
    (heading and curvature of a coarse polyline step at every facet: a steering wheel driven by it jitters)."""
    P = np.asarray(points, float)
    seg = exact.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(1)
    return int(np.clip(math.ceil(float(seg.max()) / step), 8, 300))


class Set:
    def __init__(self, name, root, card):
        self.name, self.root, self.card = name, root, card
        self._paths = {}

    def world(self, p):
        return scn.current().world(self.root) @ xf.Vector(p)

    def path_points(self, name):
        if name not in self.card.get("paths", {}):
            raise BuildError(f"set {self.name!r} has no path {name!r} ({sorted(self.card.get('paths', {}))})")
        return [tuple(self.world(p)) for p in self.card["paths"][name]["points"]]

    def path(self, name):
        """The path as a dense arc-length curve in world space (the density a set builder like the highway uses for
        its own mesh, so vehicles and targets follow the road exactly)."""
        if name not in self._paths:
            pts = self.path_points(name)
            self._paths[name] = Path(pts, samples_per_seg=samples_per_seg(pts))
        return self._paths[name]


MAKER = "mkmmd.blender.scn_ext_parts:make_set"


def run(ctx):
    sc = ctx.sc
    coll = sc.make("collection", "Sets")
    out = {}
    for spec in ctx.data.get("set", []):
        name, kind = spec["name"], spec["kind"]
        root, sub, card = sc.part("set", name, MAKER, sc, ctx, coll, spec, table=spec, files=ctx.files(spec),
                                  palette=ctx.palette, makers=[MAKER, f"library:{kind}"])
        ctx.sets[name] = Set(name, root, card)
        out[name] = {"kind": kind, "paths": sorted(card.get("paths", {})),
                     "surfaces": [s["name"] for s in card.get("use", {}).get("surface", [])],
                     "lights": len(card.get("lights", [])), "objects": len(sub.all_objects)}
        ctx.log("set", name, kind)
    sc.update()
    return out
