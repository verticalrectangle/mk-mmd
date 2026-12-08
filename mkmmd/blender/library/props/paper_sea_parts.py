"""Meshes of the paper sea (`card = "library:paper_sea"`; the rows as drawn, their motion and the card are
mkmmd.core.paper_sea): numpy only, no bpy, so tests import it. A helper module: it registers no builder.

A row is a card plate (electric_guitar_geo.slab in the x-z plane, its faces at y = -/+ half the card) cut by the
paper theatre's scissors (paper_theatre_parts.cut), with a strip of foam paper glued along its crest on the front face
(paper_theatre_parts.band along the drawn crest line, so the scissors' cut and the strip stray from each other by a
hair, as glued paper does). The back cloth and the floor are plain sheets, one quad each, facing the front and up."""
import numpy as np

from ....core import paper_sea as PS
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP = (0.12, 0.002, 0.02)              # the theatre's scissors, a little coarser along a row many metres long
SPACING = 0.12                          # the faces' fill
FOAM_T = 0.0015                         # the foam paper's thickness


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def row(r, seed):
    """One row in its own frame (its middle at x = 0, its card's middle at y = 0): the card and its foam strip."""
    h = 0.5 * PS.CARD
    card = GEO.slab(P.cut(r["outline"], seed, SNIP), _flat(-h), _flat(h), r=0.35 * PS.CARD, n=2, wall=1,
                    spacing=SPACING, mat=PS.MI[r["role"]], mat_wall=PS.MI["edge"], mat_back=PS.MI[r["role"]])
    top = r["foam"]
    n = len(top) // 2
    crest = top[:n] if top[0, 0] < top[n - 1, 0] else top[n:][::-1]
    crest = crest[np.argsort(crest[:, 0])]
    path = np.column_stack([crest[:, 0], np.full(len(crest), -h), crest[:, 1] - 0.5 * PS.FOAM[0]])
    foam = P.band(path, (0.0, -1.0, 0.0), PS.FOAM[0], FOAM_T, "pencil", lift=PS.FOAM[1] - FOAM_T)
    foam.Qm[:] = PS.MI["crest"]
    foam.Tm[:] = PS.MI["crest"]
    return S.merge([card, foam])


def sheet(w, h, mat, up=False):
    """A plain sheet w x h about the origin: in the x-z plane facing -Y, or (`up`) in the x-y plane facing +Z."""
    a, b = 0.5 * w, 0.5 * h
    if up:
        V = np.array([[-a, -b, 0.0], [a, -b, 0.0], [a, b, 0.0], [-a, b, 0.0]])
    else:
        V = np.array([[-a, 0.0, -b], [a, 0.0, -b], [a, 0.0, b], [-a, 0.0, b]])
    m = S.Mesh(V=V, Q=np.array([[0, 1, 2, 3]]), mat=mat)
    n = m.face_vectors()[0][0]
    want = np.array([0.0, 0.0, 1.0]) if up else np.array([0.0, -1.0, 0.0])
    return m if float(n @ want) > 0 else m.flip()
