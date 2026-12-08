"""The paper theatre's office (mkmmd/core/paper_theatre_office.py) and the paper office's doll chain
(mkmmd/core/paper_office.py): what is keyed lands ON its time on the set's steps, the chart's line, the chain's dolls
mirrored in turn and its anchors."""
import math

import numpy as np
import pytest

from mkmmd.core import paper_office as PO
from mkmmd.core import paper_theatre as PT
from mkmmd.core import paper_theatre_office as POF

FPS, F0 = 60.0, 361


def _opts(**office):
    return PT.options({"name": "t", "kind": "paper_theatre", "step": 12, "office": office})


def _held(opts, t):
    """The clip second of the step the set shows on the frame clip second t falls in."""
    frames, times, _ = PT.key_times(F0, F0 + 30 * 60, F0, FPS, opts["step"], opts["step_from"])
    f = F0 + math.floor(t * FPS + 1e-9)
    return times[np.searchsorted(frames, f, side="right") - 1]


def test_keys_land_on_their_frames():
    """ON the frame of each time the sheet is over the top, the tick drawn whole, the paper marked, the party down; on
    the frame of the step before, not yet."""
    flip, tick, stamp, at = 15.45, 20.2, 18.5399, 23.025
    o = _opts(flip=[flip], tick=[tick], stamp=[stamp], party=at)
    lay, office = PT.scene(o)
    d = 1.0 / 12.0
    on, before = _held(o, flip), _held(o, flip) - d
    assert POF.flip_pose(o, flip, [before, on]).tolist() == [2, 3]
    a, b = POF.tick_shown(o, tick, [_held(o, tick) - d, _held(o, tick)])
    assert a.tolist() == [True, True] and b.tolist() == [False, True]
    *_, marked = POF.paper_place(o, office, 0, np.array([_held(o, stamp) - d, _held(o, stamp)]))
    assert marked.tolist() == [False, True]
    x, y, z, _turn, _m = POF.paper_place(o, office, 0, np.array([_held(o, stamp) + POF.SLIDE + d]))
    assert np.allclose([x[0], y[0], z[0]], office.papers[0].tray)
    drop, gone = POF.party_drop(o, np.array([_held(o, at) - d, _held(o, at)]), 1.5)
    assert drop[0] > 0.1 and drop[1] < 0.02 and not gone.any()


def test_chart_line_reaches_its_heights():
    """The line's end is at the sheet's bottom for 0, its top for 1, and past it up the wall for more."""
    x0, x1, z0, z1 = POF.CHART
    keys = ((0.0, 0.3), (1.0, 0.0), (2.0, 1.0), (3.0, 2.5))
    o = _opts(line=[list(k) for k in keys])
    for k, (t, v) in enumerate(keys[1:], start=1):
        p = POF.line_progress(o, keys, [_held(o, t)])[0]
        assert p == pytest.approx(k)
        end = POF.line_path(keys, p)[-1]
        assert end[2] == pytest.approx(z0 + v * (z1 - z0), abs=1e-6)
        assert x0 < end[0] < x1
    assert POF.line_path(keys, 3.0)[:, 2].max() > z1 + 0.5
    assert POF.line_progress(o, keys, [_held(o, 2.0) - 3.0 / 12.0])[0] == pytest.approx(1.0)   # the next not begun


def test_doll_chain_mirrored_in_turn_and_its_anchors():
    """Dolls next to the middle are mirrored, the next not; each is out ON the moment `open` reaches it; the anchors are
    the end dolls' free hands, `middle` / 2 plus every doll's hand-to-hand width out from the middle."""
    assert [PO.mirrored(p) for p in (1, 2, 3, 4)] == [True, False, True, False]
    A = np.zeros((100, 80))
    A[10:100, 36:44] = 1.0                                 # a body
    A[30:36, 4:72] = 1.0                                   # arms out
    mpp, axis, hands, head = PO.figure(A, 0.9)
    (xl, _zl), (xr, _zr) = hands
    assert xr - xl == pytest.approx(67 * mpp) and head[1] == pytest.approx(0.9)
    _s, w_plain, _z = PO.doll_frame(hands, False)
    _s, w_mirror, _z = PO.doll_frame(hands, True)
    assert w_plain == pytest.approx(w_mirror) == pytest.approx(xr - xl)
    o = PO.chain_options({"count": 4, "middle": 0.7, "open": [[7.0436, 0], [8.1652, 4]], "step": 12})
    assert PO.unfold_times(o) == pytest.approx([7.324, 7.6044, 7.8848, 8.1652])
    t = np.array([7.0, PO._land(o, 7.324) + 1e-4])
    a = PO.hinge_angles(o, t)
    assert abs(a[0, 0]) == pytest.approx(math.pi) and abs(a[0, 1]) < 0.01
    assert a[1, 1] == pytest.approx(math.pi)              # the next is still folded, the other way
    card = PO.chain_card("dolls", o, {}, hands, 0.5, ["dolls_hand_R", "dolls_hand_L"], {})
    anchors = {a["name"]: a for a in card["use"]["anchor"]}
    reach = 0.35 + 4 * (xr - xl)
    assert anchors["hand_R"]["point"][0] == pytest.approx(reach, abs=1e-4)
    assert anchors["hand_L"]["point"][0] == pytest.approx(-reach, abs=1e-4)
    assert anchors["hand_R"]["object"] == "dolls_hand_R"
    z = PO.chain_options({"count": 3, "middle": 0.54, "zigzag": 36.0})       # open all along: a folded strip standing
    absolute = np.cumsum(PO.hinge_angles(z, np.array([0.0]))[:, 0])
    assert np.degrees(absolute) == pytest.approx([-36.0, 36.0, -36.0])      # the first toward the lens, then in turn
    zc = {a["name"]: a for a in PO.chain_card("dolls", z, {}, hands, 0.5, ["e_R", "e_L"], {"body": "b"})["use"]["anchor"]}
    assert zc["hand_R"]["point"][0] == pytest.approx(0.27 + 3 * (xr - xl) * math.cos(math.radians(36.0)), abs=1e-4)
    assert zc["hold_L"]["point"] == pytest.approx([-0.27, 0.0, 0.5]) and zc["hold_L"]["object"] == "b"


def test_flip_chart_cheated_on_its_cut_frame_with_its_boxes():
    """`easel` moves the flip chart ON the frame of its key (not the set's step before it, which would show the jump in
    the shot before the cut); before the first key it stands at EASEL; the boxes' use points ride empties under it."""
    o = _opts(flip=[15.6833], tick=[20.2166], easel=[[18.539, 0.3, 0.62, 50.0]])
    oo = o["office"]
    assert POF.easel_place(oo, 18.5) == pytest.approx(POF.EASEL[:3] + (0.0,))
    assert POF.easel_place(oo, 18.539) == pytest.approx((0.3, 0.62, 50.0, 0.0))
    frames = POF.easel_frames(oo, F0, FPS)
    assert frames[0][1:4] == pytest.approx(POF.EASEL[:3]) and frames[1][0] == F0 + 1112
    lay, office = PT.scene(o)
    look, _info = POF.card_extra("t", o, lay, office)
    box1 = next(u for u in look if u["name"] == "box1")
    assert box1["object"] == "t_easel_box1" and "t_easel_box1" in POF.objects("t", lay, office)
    with pytest.raises(PT.TheatreError):
        _opts(easel=[[19.0, 0.3, 0.6, 0.0], [18.0, 0.3, 0.6, 0.0]])


def test_star_sticker_is_there_on_its_time_rimmed_behind():
    """The star sticker shows ON `on` (on its steps), not a step before; its rim card is wider than the star and
    behind it (toward +Y, away from the lens)."""
    o = PO.star_options({"on": 4.1, "step": 12})
    assert not PO.hat_shown(o, [_held(o, 4.1) - 1.0 / 12.0])[0] and PO.hat_shown(o, [_held(o, 4.1)])[0]
    m = PO.star_meshes(o)
    star, rim = m["star"][0].V, m["rim"][0].V
    assert np.ptp(rim[:, 0]) > np.ptp(star[:, 0]) and rim[:, 1].mean() > star[:, 1].mean()
    assert np.ptp(star[:, 2]) == pytest.approx(2 * 0.028, rel=0.15)


def test_stick_mask_centres_its_face_and_holds_its_stick_below():
    """The picture is cropped to its face with a margin (the rim runs round the chin too), the face `height` m tall
    with its middle at the origin, and the stick's end (where a hand works it) `stick` m under the card's bottom."""
    P = np.zeros((200, 300, 4))
    P[50:150, 100:180, 3] = 1.0                            # a face 100 px tall off the picture's middle
    crop, pad = PO.mask_picture(P)
    assert crop.shape[:2] == (100 + 2 * pad, 80 + 2 * pad) and pad == 6
    assert crop[:pad, :, 3].max() == 0.0 and crop[-pad:, :, 3].max() == 0.0
    mpp, axis, lift = PO.mask_frame(crop.shape, pad, 0.3)
    assert mpp * 100 == pytest.approx(0.3) and axis == pytest.approx(0.5 * (80 + 2 * pad - 1))
    assert lift == pytest.approx(-0.5 * crop.shape[0] * mpp)
    o = PO.mask_options({"picture": "face.png", "height": 0.3, "stick": 0.9})
    stick = {a["name"]: a for a in PO.mask_card("mask", o, {}, 0.25)["use"]["anchor"]}["stick"]
    assert stick["point"][2] == pytest.approx(-1.05)
    m = PO.stick_meshes(o, 0)[0]
    assert m.V[:, 2].min() == pytest.approx(-1.05) and m.V[:, 2].max() == pytest.approx(-0.15 + 0.45 * 0.3)
    with pytest.raises(PO.OfficeError):
        PO.mask_options({})
