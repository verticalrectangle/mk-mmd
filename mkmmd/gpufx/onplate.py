"""Frame effects drawn on a shot's plate before a quad insert sets it into the host frame (mkmmd.core.quad; docs/design.md:
Transitions and inserts): the `[[fx]]` entries whose `shots` name the shot, each as its kind's module draws it on the
cut's frame, but reading the plate instead of the cut's frame and its layers through the shot's own camera (the figure
and point layers under `<key>@<shot>`, mkmmd.core.quad.plate_items). An entry that reads frames before its own (an echo,
a trail, a slitscan, a mosh: mkmmd.core.framefx.sources) or that mkr-post cannot draw is left out of the plate: the
opening shows the shot without it.

    ops(ffx, plan, shot, frame)     (the mkr-post ops of the entries on `shot`'s plate at `frame`, the entries left out)"""
import copy

from ..core import framefx as FX
from ..core import quad as QD
from ..core import transition as TR


class _PlatePaths:
    """mkmmd.gpufx.Paths seen from `shot`'s plate: its frame is the plate, its layers those read through its camera."""

    def __init__(self, base, shot):
        self.base, self.shot = base, shot
        self.files, self.src, self.size, self.plan = base.files, base.src, base.size, base.plan
        self.scratch = base.scratch

    def frame(self, g):
        p = self.src / TR.plate_rel(self.shot, g)
        return p if p.is_file() else None

    def figure(self, key, g):
        return self.base.figure(QD.on_plate_key(key, self.shot), g)

    def plate(self, shot, g):
        return self.base.plate(shot, g)

    def fits(self, path):
        return self.base.fits(path)


def ops(ffx, plan, shot, frame):
    """(ops, left out): the mkr-post ops of the entries drawn on `shot`'s plate at `frame`, in table order, and the
    entries left out there (reading other frames, or not drawn by mkr-post)."""
    from .. import postgpu as PG
    on = copy.copy(ffx)                                 # the same entries and settings, the plate's files and points
    on.paths = _PlatePaths(ffx.paths, shot)
    on._point_of = lambda key, g: ffx._point_of(QD.on_plate_key(key, shot), g)
    out, left = [], []
    for fx in QD.plate_fx(plan, shot, frame):
        e = ffx.entry_at(fx, frame) if ffx._pairs else fx
        if FX.sources(e, frame, ffx.frame0):
            left.append(e)
            continue
        got = PG.ops(on, e, frame)
        if got is None:
            left.append(e)
            continue
        out += got
    return out, left
