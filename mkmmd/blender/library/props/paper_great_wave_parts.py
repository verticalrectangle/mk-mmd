"""Meshes of the great paper wave (`card = "library:paper_great_wave"`; the drawings, the motion and the card are
mkmmd.core.paper_great_wave): numpy only, no bpy, so tests import it. A helper module: it registers no builder.

The body and the curl are card plates (electric_guitar_geo.slab in the x-z plane, faces at y = -/+ half the card), cut
by the paper theatre's scissors; the bands are strips of paper glued on the body's front (paper_theatre_parts.band),
the claws and the drops thin plates of foam paper (shell.rounded_panel, turned up into the x-z plane), each layer
`LAYER` nearer the front than the one under it."""
import numpy as np

from ....core import paper_great_wave as GW
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP = (0.1, 0.002, 0.015)              # the theatre's scissors at the wave's size
SNIP_FINE = (0.04, 0.001, 0.008)        # round the claws and the drops
SPACING = 0.12
PAPER = 0.002                           # the glued papers' thickness


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def _slab(outline, y0, y1, front, back, seed, spacing=SPACING):
    return GEO.slab(P.cut(outline, seed, SNIP), _flat(y0), _flat(y1), r=0.35 * (y1 - y0), n=2, wall=1,
                    spacing=spacing, mat=GW.MI[front], mat_wall=GW.MI["edge"], mat_back=GW.MI[back])


def _panel(outline, y_front, mat, seed, snip=SNIP_FINE):
    """A thin plate of paper in the x-z plane, its front face at y = y_front (facing -Y)."""
    m = S.rounded_panel(P.cut(outline, seed, snip), PAPER, r_edge=0.4 * PAPER, n=2, r_back=0.4 * PAPER,
                        mat=GW.MI[mat])
    return m.rot(rx=90.0).moved((0.0, y_front + PAPER, 0.0))


def _band(path, y, width, role):
    P3 = np.column_stack([path[:, 0], np.full(len(path), y), path[:, 1]])
    m = P.band(P3, (0.0, -1.0, 0.0), width, PAPER, "pencil", lift=0.0)
    m.Qm[:] = GW.MI[role]
    m.Tm[:] = GW.MI[role]
    return m


def _drop(x, z, r, y_front, seed):
    a = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    return _panel(np.column_stack([x + r * np.cos(a), z + r * np.sin(a)]), y_front, "claw", seed)


def body(O, seed):
    """The wave's body with its bands, its fringe, the lip's claws and their drops, in the wave's frame."""
    h = 0.5 * GW.CARD
    parts = [_slab(GW.body_outline(O), -h, h, "body", "body", seed)]
    for k, (role, path, w) in enumerate(GW.bands(O)):
        parts.append(_band(path, -h - GW.LAYER * 0.5, w, role))
    parts.append(_panel(GW.fringe(GW.crest_path(O), -1, O), -h - GW.LAYER, "claw", seed + 1, SNIP))
    for k, f in enumerate(GW.claws(GW.lip_edge(O), O["claws"])[0]):
        parts.append(_panel(f, -h - GW.LAYER, "claw", seed + 30 + k))
    for k, (x, z, r) in enumerate(GW.drops(O)):
        parts.append(_drop(x, z, r, -h - 2 * GW.LAYER, seed + 10 + k))
    return S.merge(parts)


def lip(O, seed, k=0):
    """Curl panel k (GW.lips: 0 the lip, 1 its tip) in its hinge's frame (the hinge along X at the origin, the sheet
    up +Z): its front `lip`, its back the hollow's `inside`, each one flat colour, and, on the panel that ends the
    curl, its far edge cut into claws reaching past it, a drop off each, on both faces."""
    h = 0.5 * GW.CARD
    _name, L, edge, clawed = GW.lips(O)[k]
    parts = [_slab(L, -h, h, "lip", "inside", seed, spacing=0.3)]
    if clawed:
        fingers, flung = GW.claws(edge, O["claws"], spread=True)
        for j, f in enumerate(fingers):
            parts.append(_panel(f, -h - GW.LAYER, "claw", seed + 1 + j))
            parts.append(_panel(f, h + GW.LAYER - PAPER, "claw", seed + 41 + j).moved((0.0, PAPER, 0.0)))
        for j, (x, z, r) in enumerate(flung):
            parts.append(_drop(x, z, r, -h - GW.LAYER, seed + 21 + j))
            parts.append(_drop(x, z, r, h + GW.LAYER - PAPER, seed + 61 + j).moved((0.0, PAPER, 0.0)))
    return S.merge(parts)


def facing(mesh, f):
    """The wave drawn curling toward +X, turned to curl toward -X when f < 0 (mirrored in x, its faces turned back out)."""
    return mesh if f > 0 else mesh.mirrored_x().flip()
