"""The card surfboard, bpy-free (mkmmd.core.paper_surfboard and its meshes, mkmmd.blender.library.props.
paper_surfboard_parts): the board is its size lying flat with the deck up and the nose to -Y, the stripe lies on the deck
inside the outline, the fin hangs under the tail, and the anchors sit on the board where the card says."""
import numpy as np
import pytest

from mkmmd.blender.library.props import paper_surfboard_parts as SBP
from mkmmd.core import paper_surfboard as SB


def _faces(m):
    return np.concatenate([m.Qm, m.Tm]), np.concatenate(m.face_centres()), np.concatenate(m.face_vectors())


@pytest.fixture(scope="module")
def board():
    return SBP.board(True)


def test_the_board_is_its_size_lying_flat_deck_up_nose_forward(board):
    assert board.is_closed()
    lo, hi = board.V.min(0), board.V.max(0)
    assert hi[0] - lo[0] == pytest.approx(SB.WIDTH, abs=0.01)
    assert hi[1] - lo[1] == pytest.approx(SB.LENGTH, abs=0.01)
    mats, C, n = _faces(board)
    deck = C[mats == SB.MI["deck"]]
    up = n[mats == SB.MI["deck"]][:, 2]
    down = n[mats == SB.MI["bottom"]][:, 2]
    assert (up > 0).mean() > 0.9 and (down < 0).mean() > 0.9                # the deck faces up, the bottom down
    assert deck[:, 2].max() == pytest.approx(SB.THICK, abs=0.002)
    P = SB.outline()
    nose = P[np.argmin(P[:, 1])]
    assert abs(nose[0]) < 0.02 and nose[1] < -1.0                           # a point at -Y; the tail is cut square
    tail = P[P[:, 1] > SB.LENGTH / 2 - 0.002]
    assert np.ptp(tail[:, 0]) > 0.15


def test_the_stripe_lies_on_the_deck_and_the_fin_under_the_tail(board):
    mats, C, _n = _faces(board)
    st = C[mats == SB.MI["stripe"]]
    assert st[:, 2].min() > SB.THICK - 0.002 and st[:, 2].max() < SB.THICK + 0.004
    assert np.all(np.abs(st[:, 0]) <= SB.half_width(st[:, 1] + SB.LENGTH / 2) + 0.005)
    fin = C[mats == SB.MI["fin"]]
    assert fin[:, 2].max() <= 0.001 and fin[:, 2].min() < -0.15 and fin[:, 1].min() > 0.6
    assert SBP.board(False).V[:, 2].min() > -0.001


def test_the_anchors_sit_on_the_board():
    card = SB.card("b", SB.options({}), SB.ROLES)
    use = card["use"]
    feet = use["feet"][0]
    assert feet["floor_z"] == SB.THICK and feet["L"][1] < 0 < feet["R"][1]
    for g in use["grip"]:                                                    # the hand on the rail, inside its edge
        x, y, z = g["point"]
        assert x == pytest.approx(float(SB.half_width(y + SB.LENGTH / 2)), abs=1e-4) and 0 < z < SB.THICK
    a = {x["name"]: x for x in use["anchor"]}
    assert a["tail"]["point"][1] == pytest.approx(SB.LENGTH / 2) and a["tail"]["dir"] == [0.0, 1.0, 0.0]
    up = {g["name"]: g for g in use["grip"]}["upright"]["point"][1]
    assert 1.1 < SB.LENGTH / 2 - up < 1.35                                   # about shoulder high when stood on end
    assert card["colliders"][0]["object"] == "b_col_deck"


def test_a_short_stripe_ends_where_it_is_told():
    full = SB.stripe()[:, 1] + SB.LENGTH / 2                                 # metres from the nose tip
    short = SB.stripe(0.8)[:, 1] + SB.LENGTH / 2
    assert short.max() == pytest.approx(0.8) and full.max() > 1.9 and short.min() == pytest.approx(full.min())
    assert SB.options({"stripe_to": 0.8})["stripe_to"] == 0.8 and SB.options({})["stripe_to"] is None
    with pytest.raises(ValueError):
        SB.options({"stripe_to": 3.0})
