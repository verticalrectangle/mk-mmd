"""Meshes of the card surfboard (`card = "library:paper_surfboard"`; the outlines and the card are
mkmmd.core.paper_surfboard): numpy only, no bpy, so tests import it. A helper module: it registers no builder.

Every piece is cut with the paper theatre's scissors (paper_theatre_parts.cut, at this prop's size) and made a closed
card plate with rolled edges (electric_guitar_geo.slab drawn in the x-z plane and turned flat; the fin a
shell.rounded_panel): the board (its deck,
its cut edge and its bottom each their own material), the stripe of thinner card glued down the deck, and the fin
standing under the tail along the board."""
import numpy as np

from ....core import paper_surfboard as SB
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP = {"board": (0.06, 0.0012, 0.008), "stripe": (0.04, 0.0008, 0.006), "fin": (0.03, 0.0006, 0.004)}
SPACING = {"board": 0.03, "stripe": 0.02}
FLAT = (-90.0, 0.0, 0.0)         # the x-z plane drawn in -> the deck's plane (its front face, -y, turns up)
FIN_PLANE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # the fin's panel (x along, y down, its
#                                   thickness z) -> the board's y-z plane


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def _plate(ring, y0, y1, mats, spacing):
    front, wall, back = mats
    return GEO.slab(ring, _flat(y0), _flat(y1), r=0.35 * (y1 - y0), n=2, wall=1, spacing=spacing, mat=front,
                    mat_wall=wall, mat_back=back)


def board(fin=True, stripe_to=None):
    """The whole board in the prop's frame (deck up, nose -Y); the stripe ends `stripe_to` m from the nose tip (None:
    near the tail)."""
    seed = P.seed_of("paper_surfboard")
    T = SB.THICK
    deck = _plate(P.cut(SB.outline(), seed, SNIP["board"]), -T, 0.0,
                  (SB.MI["deck"], SB.MI["rail"], SB.MI["bottom"]), SPACING["board"]).rot(*FLAT)
    st = SB.STRIPE["thick"]
    stripe = _plate(P.cut(SB.stripe(stripe_to), seed + 1, SNIP["stripe"]), -T - st, -T + 0.0005,
                    (SB.MI["stripe"],) * 3, SPACING["stripe"]).rot(*FLAT)
    parts = [deck, stripe]
    if fin:
        t = SB.FIN["thick"]
        fin = S.rounded_panel(P.cut(SB.fin_outline(), seed + 2, SNIP["fin"]), t, r_edge=0.3 * t, n=2, r_back=0.3 * t,
                              mat=SB.MI["fin"])
        parts.append(fin.apply(FIN_PLANE, (-0.5 * t, 0.0, 0.0)))
    return S.merge(parts)
