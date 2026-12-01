"""The paper drum kit (mkmmd.core.paper_drum_kit, no bpy): the card's use points where a seated drummer's hips, feet and
sticks go, a compact footprint under its origin, every struck part drawn ON its hit's frame, and every piece a closed
solid."""
import math

import numpy as np

from mkmmd.blender.library.sets import paper_theatre_parts as PTP
from mkmmd.core import paper_drum_kit as DK
from mkmmd.core import paper_theatre as PT


def _use(card, kind, name):
    return next(u for u in card["use"][kind] if u["name"] == name)


def test_the_card_seats_her_puts_her_feet_on_the_pedals_and_the_sticks_over_the_drums():
    card = DK.card("kit", DK.ROLES, DK.options({}), [], (1.0, 0.8, 1.0))
    sit, feet = _use(card, "sit", "seat"), _use(card, "feet", "pedals")
    assert sit["facing"] == [0, -1, 0] and math.isclose(sit["hip"][2] - sit["seat_z"], 0.075, abs_tol=1e-4)
    L, R = np.array(feet["L"]), np.array(feet["R"])
    assert L[0] > 0.15 > 0.0 > R[0] and L[1] < sit["hip"][1] - 0.2 and R[1] < sit["hip"][1] - 0.2   # in front of her
    A = {u["name"]: u for u in card["use"]["anchor"]}
    assert np.allclose(A["kick_pedal"]["point"], R) and np.allclose(A["hat_pedal"]["point"], L)
    hip = np.array(sit["hip"])
    sn = np.array(A["snare"]["point"])
    (cx, cy), top, r = DK.snare_centre(), DK.SNARE[2], DK.SNARE[3]
    assert top < sn[2] < top + 0.006 and A["snare"]["normal"] == [0.0, 0.0, 1.0]
    assert 0.025 < math.hypot(sn[0] - cx, sn[1] - cy) < 0.045                          # a little off its middle...
    assert math.hypot(*(sn[:2] - hip[:2])) < math.hypot(cx - hip[0], cy - hip[1])         # ...toward her
    c, ztop, _zb, _d = DK.hat_layout()
    ht = np.array(A["hat"]["point"])
    assert math.isclose(math.hypot(*(ht[:2] - c)), DK.HAT[3] - 0.04, abs_tol=1e-3)       # 4 cm in from the edge
    assert abs(ht[2] - (ztop + float(DK.bow("hat", DK.HAT[3] - 0.04)))) < 1e-3          # on the top cymbal
    cp, _yaw, n, e = DK.cymbal_layout()
    cy_ = np.array(A["cymbal"]["point"])
    assert np.allclose(A["cymbal"]["normal"], n, atol=1e-3) and math.isclose(math.degrees(math.acos(n[2])), 15.0)
    assert math.isclose((cy_ - cp) @ e, DK.CYMBAL[3] - 0.05, abs_tol=1e-3)               # 5 cm in, on her side
    kick = np.array(A["kick"]["point"])
    assert math.isclose(kick[1], DK.KICK[1], abs_tol=1e-3) and A["kick"]["normal"] == [0.0, 1.0, 0.0]
    shoulder = hip + (0.0, -0.03, 0.375)                                                  # her arms are short
    for k in ("snare", "hat", "cymbal"):
        assert np.linalg.norm(np.array(A[k]["point"]) - shoulder) < 0.6, k
    for side, over in (("L", sn), ("R", ht)):
        g = _use(card, "grip", f"stick_{side}")
        tip, center, axis = np.array(g["tip"]), np.array(g["center"]), np.array(g["axis"])
        assert g["type"] == "hold" and g["object"] == f"kit_stick_{side}"
        assert np.allclose(tip, over + (0.0, 0.0, DK.HOVER), atol=1e-3)                   # its tip over its drum
        assert np.allclose(center + (DK.STICK[0] - DK.STICK[1]) * axis, tip, atol=2e-3)
    assert {u["name"] for u in card["use"]["look"]} == {"snare", "hat", "cymbal", "kick"}


def test_the_footprint_is_compact_and_its_middle_is_the_origin():
    lo, hi = DK.footprint()
    size, mid = hi - lo, 0.5 * (lo + hi)
    assert size[0] < 1.06 and size[1] < 0.82 and abs(lo[2]) < 0.006
    assert abs(mid[0]) < 0.015 and abs(mid[1]) < 0.015


def test_every_struck_part_moves_on_its_hit_and_is_drawn_on_its_frame():
    o = DK.options({"kick": [0.5, 0.72], "snare": 1.0, "hat": [1.5, 2.75], "cymbal": [2.0], "open": [[2.6, 3.0]]})
    fps, frame0 = 60.0, 361
    keys, t, interp = DK.grid(181, 600, frame0, fps, o)
    assert interp == "CONSTANT"
    for s in (0.5, 0.72, 1.0, 1.5, 2.0, 2.6, 2.75, 3.0):                                 # a key ON every moment
        f = frame0 + round(s * fps)
        assert np.any(np.isclose(keys, f - 0.5)), s
    assert np.diff(keys).min() >= 2.9                                                      # nothing crammed before one
    M = DK.motion(o, t, fps)

    def at(s):
        return int(np.argmin(np.abs(t - round(s * fps) / fps)))
    hit = DK.beater_hit()
    for s in (0.5, 0.72):
        k = at(s)
        assert math.isclose(M["beater"][k], hit) and M["kick_head"][k] < 0.2            # in, the head given
        assert math.degrees(hit - M["beater"][k - 1]) > DK.BEATER[2] - 3.0                # back up the step before
        assert math.isclose(-math.degrees(M["footboard"][k]), DK.PEDAL[3])                # the board down ON it
    assert math.degrees(hit - M["beater"][at(0.72) - 1]) > DK.BEATER[2]                    # lifting early for the next
    k = at(1.0)
    assert M["snare_head"][k] < 0.2 and M["snare_head"][k - 1] == 1.0 and abs(M["snare_z"][k]) > 0.001
    k = at(1.5)
    assert math.isclose(math.degrees(M["hat_tip"][k]), DK.HAT_TIP[0]) and M["hat_tip"][k - 1] == 0.0
    k = at(2.0)
    assert math.isclose(-math.degrees(M["cymbal"][k]), DK.CYMBAL[4] + DK.CYMBAL_TIP[0])  # the struck edge down ON it
    assert abs(-math.degrees(M["cymbal"][at(2.8)]) - DK.CYMBAL[4]) < 1.0                  # swung back and still
    assert M["hat_lift"][at(2.6)] == DK.HAT[4] and M["hat_lift"][at(2.6) - 1] == 0.0      # opens ON its time
    assert M["hat_lift"][at(3.0)] == 0.0 and M["hat_lift"][at(3.0) - 1] == DK.HAT[4]      # closed ON its time
    assert math.isclose(math.degrees(M["hat_top_tip"][at(2.75)]), DK.HAT_TIP[0])          # struck open: the top alone


def test_every_piece_is_a_closed_outward_solid():
    for p in DK.parts():
        for k, x in enumerate(p.pieces):
            m = PTP.plate_mesh(x._replace(role="cardboard", edge=None), k) if isinstance(x, PT.Plate) else x
            assert m.is_closed() and m.volume() > 0, (p.key, k)
