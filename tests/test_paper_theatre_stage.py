"""The paper theatre café's stage and house (mkmmd.core.paper_theatre_stage and its meshes in paper_theatre_parts, no
bpy): a café without it is built as it was and the option is checked; the rose window is a halo behind her head from
close in front; the house keeps a clearing round the whole figure's table and seats every figure on a chair facing the
stage; the crowd bobs out of step on the set's steps and looks up ON its time; the stars jerk ON theirs; a picture card
is cut round its figure, its back mirrored; every piece is a closed outward solid."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.sets import paper_theatre_parts as P
from mkmmd.core import paper_cafe as CF
from mkmmd.core import paper_theatre as PT
from mkmmd.core import paper_theatre_cafe as PC
from mkmmd.core import paper_theatre_pond as PP
from mkmmd.core import paper_theatre_stage as PS

STAGE = {"cards": ["a", "b"], "bob": {"every": 0.4392, "at": 0.23}, "look_up": [[21.34, 42.4]],
         "stars": [2.28, 2.61, 2.8, 3.44]}
SPEC = {"name": "theatre", "kind": "paper_theatre", "step": 12, "cafe": {"stage": STAGE}}


def _scene(**stage):
    o = PT.options(dict(SPEC, cafe={"stage": dict(STAGE, **stage)}))
    lay, cafe = PT.scene(o)
    return o, lay, cafe


def _motion(o, lay, cafe):
    _k, times, _i = PT.key_times(1, 3101, 361, 60.0, o["step"], o["step_from"])
    ch, _hidden, _f = PC.motion(o, lay, cafe, times)
    return times, {(c.object, c.path, c.index): c.values for c in ch}


def test_options_and_a_cafe_without_a_stage_is_left_alone():
    for bad in ({"tables": 4}, {"bob": {"every": 0.0}}, {"look_up": [[5.0, 4.0]]}, {"cards": "a"}, {"mic": [0.0]},
                {"stars": "now"}):
        with pytest.raises(PT.TheatreError):
            PT.options(dict(SPEC, cafe={"stage": bad}))
    plain = PT.options({"name": "t", "kind": "paper_theatre", "cafe": {"hole": 29.4, "slap": 30.3}})
    lay, cafe = PT.scene(plain)
    assert cafe.stage is None and cafe.patch_tape is None and not set(PT.STAGE_ROLES) & set(PT.roles(plain))
    assert not [n for n in PC.objects("t", lay, cafe) if "crowd" in n or "house" in n]
    o, lay, cafe = _scene()
    roles = PT.roles(o)
    assert set(PT.STAGE_ROLES) <= set(roles) and roles["sky"][0] == PT.STAGE_TONES["sky"][0]
    assert cafe.at == PS.STAGE_HOLE and o["cafe"]["stage"]["look_up"] == ((21.34, 42.4),)


def test_the_rose_window_is_a_halo_behind_her_head_seen_from_close_in_front():
    """From a camera at her eyes 1.3 m in front of her, her head's middle and her ears' roots are seen inside the rose
    window, well inside its rim; every pane lies under the tracery's disc."""
    _o, lay, _cafe = _scene()
    zc, R = PS.ROSE
    eye = np.array([0.0, -1.3, 1.42])
    for p, share in ((np.array([0.0, 0.0, 1.38]), 0.4), (np.array([0.06, 0.0, 1.55]), 0.8),
                     (np.array([-0.06, 0.0, 1.55]), 0.8)):
        t = (PC.WALL_Y - eye[1]) / (p[1] - eye[1])
        q = eye + t * (p - eye)
        assert math.hypot(q[0], q[2] - zc) < share * R
    rose = next(p for p in lay.statics if p.name == "rose").plates[0]
    panes = next(p for p in lay.statics if p.name == "panes").plates
    assert len(rose.holes) == len(panes) == 16
    for pl in panes:
        assert np.hypot(pl.outline[:, 0], pl.outline[:, 1] - zc).max() < R + PS.ROSE_RING
        assert rose.y < pl.y < PC.WALL_Y


def test_the_house_keeps_clear_of_her_table_and_seats_every_figure_facing_the_stage():
    _o, lay, cafe = _scene()
    tx, ty = cafe.stage.table
    figs = cafe.stage.figures
    assert len(figs) == 8 and [f.kind for f in figs].count("card") == 2
    for f in figs:
        assert math.hypot(f.at[0] - tx, f.at[1] - ty) >= PS.CLEAR
        assert f.at[2] == pytest.approx(PS.HOUSE_Z + CF.SEAT_Z + PS.SEAT_UP)
        assert any(math.hypot(f.at[0] - x, f.at[1] - 0.03 - y) < 1e-9 for x, y, _k in PS.seats(cafe.stage.table))
    seats = PS.seats(cafe.stage.table)
    assert [figs[i].kind for i in PS.CARD_SEATS[:2]] == ["card", "card"]
    moved = PS.seats((-0.9, -1.9))                         # a table moved onto another: that one and its chairs go
    assert len(moved) < len(seats)
    for p in lay.statics:                                  # the house stands on its floor, behind the riser's front
        if p.name.startswith("table") or p.name in ("street", "street_city", "house_wall_L", "house_wall_R"):
            assert p.at[2] == PS.HOUSE_Z and p.at[1] <= PT.FLOOR_FRONT


def test_the_crowd_bobs_out_of_step_and_looks_up_on_its_time():
    """Held on the set's steps, each figure is down on its own beat (out of step with the others, within `spread`) and
    up a hop's height between; every head is down before 21.34, up ON it for the first and within LOOK[4] s for the
    rest, back down by 42.4 and after."""
    o, lay, cafe = _scene()
    times, val = _motion(o, lay, cafe)
    rest = PS.HOUSE_Z + CF.SEAT_Z + PS.SEAT_UP
    lows = []
    for f in cafe.stage.figures:
        z = val[(f.name, "location", 2)]
        assert z.min() == pytest.approx(rest, abs=0.002) and 0.012 < z.max() - rest < 0.03
        u = times[(times > 5.0) & (times < 9.0)]
        lows.append(u[np.argmin(z[(times > 5.0) & (times < 9.0)])] % 0.4392)
    assert np.ptp(lows) > 0.04
    held = lambda t: np.searchsorted(times, t, side="right") - 1          # noqa: E731  the step held on t's frame
    first = min(cafe.stage.figures, key=lambda f: f.delay)
    head = val[(first.name + "_head", "rotation_euler", 0)] if first.kind == "patron" else \
        val[(first.name, "rotation_euler", 0)]
    full = math.radians(PS.LOOK[0] if first.kind == "patron" else PS.LOOK[2])
    assert head[held(21.34)] <= -0.95 * full and abs(head[held(21.0)]) < 1e-9
    for f in cafe.stage.figures:
        key = (f.name + "_head", "rotation_euler", 0) if f.kind == "patron" else (f.name, "rotation_euler", 0)
        v = val[key]
        assert abs(v[held(21.1)]) < 1e-9 and v[held(21.34 + PS.LOOK[4] + 0.02)] < -0.9 * abs(v).max() / 1.2
        assert abs(v[held(44.0)]) < 0.02


def test_the_stars_jerk_on_their_times():
    o, lay, cafe = _scene()
    times, val = _motion(o, lay, cafe)
    o2, lay2, cafe2 = _scene(stars=None)
    _t2, still = _motion(o2, lay2, cafe2)
    for h in [h for h in lay.hangs if h.kind == "star"]:
        z, z0 = val[(h.name, "location", 2)], still[(h.name, "location", 2)]
        for when in STAGE["stars"]:
            k = np.searchsorted(times, when, side="right") - 1          # the step held on its frame
            assert z[k] - z0[k] > 0.01                     # up its thread ON the time
        before = times < PP.land(o, 2.28)
        assert np.allclose(z[before], z0[before])


def test_a_picture_card_is_cut_round_both_figures_with_a_rim_and_its_back_is_mirrored():
    """The card is the front's figure and the back's mirrored, together, grown by the rim all round but at the seat
    (its bottom edge on z = 0), her axis on x = 0; the back's picture is read mirrored; the print is the picture over
    the card's paper."""
    h, w, mpp, axis = 400, 300, 0.002, 150.0
    yy, xx = np.mgrid[0:h, 0:w]
    body = ((xx - 150) ** 2 + (yy - 110) ** 2 < 60 ** 2) | ((xx > 90) & (xx < 210) & (yy > 160))
    front = body | ((xx >= 210) & (xx < 250) & (yy > 60) & (yy < 200))     # a raised arm on the picture's right
    back = body[:, ::-1] | ((xx >= 205) & (xx < 241) & (yy > 230) & (yy < 300))   # from behind: an elbow on its right
    outline = PS.card_outline(front.astype(float), back.astype(float), mpp, axis)
    rim = PS.CARD_RIM
    assert outline[:, 1].min() == pytest.approx(0.0, abs=0.004)
    assert outline[:, 1].max() == pytest.approx((h - 51) * mpp + rim, abs=0.006)       # the head's top, row 51
    assert outline[:, 0].max() == pytest.approx((250 - axis) * mpp + rim, abs=0.006)       # the front's arm
    assert outline[:, 0].min() == pytest.approx((w - 241 - axis) * mpp - rim, abs=0.006)  # the back's elbow, mirrored
    V = np.array([[0.1, 0.0, 0.5], [-0.1, 0.0, 0.5]])
    uf, ub = PS.card_uv(V, mpp, axis, (h, w)), PS.card_uv(V, mpp, axis, (h, w), back=True)
    assert uf[0, 0] == pytest.approx((axis + 50) / w) and ub[0, 0] == pytest.approx(1.0 - (axis + 50) / w)
    assert uf[:, 1] == pytest.approx(0.5 / (mpp * h)) and uf[:, 1] == pytest.approx(ub[:, 1])
    rgba = np.zeros((h, w, 4))
    rgba[front] = (0.2, 0.4, 0.6, 1.0)
    out = PS.on_card(rgba, (1.0, 0.98, 0.95))
    assert (out[..., 3] == 1.0).all() and np.allclose(out[front, :3], (0.2, 0.4, 0.6))
    assert np.allclose(out[110, 85, :3], (1.0, 0.98, 0.95))                    # the card's own paper round her


def test_every_stage_piece_is_a_closed_outward_solid():
    o, lay, cafe = _scene()
    new = ("base", "wall", "rose", "panes", "border", "mic_mark", "house_floor", "table1", "street", "street_city",
           "house_wall_L", "house_flies")
    for part in [p for p in lay.statics if p.name in new] + [cafe.patch, cafe.patch_tape] + \
            [h.part for h in lay.hangs] + [f.part for f in cafe.stage.figures] + \
            [f.head for f in cafe.stage.figures if f.head is not None]:
        m = P.part_mesh(part, 1)
        assert m.is_closed() and m.volume() > 0, part.name
    fig = np.pad(np.ones((60, 40)), 5)
    pl = PT._plate("card_edge", PS.card_outline(fig, fig, 0.01, 25.0), -0.0015, 0.003, PT.SNIP_FINE)
    m = P.card_mesh(pl, 1, lambda V: np.zeros((len(V), 2)), lambda V: np.ones((len(V), 2)))
    assert m.is_closed() and m.volume() > 0 and set(np.unique(np.concatenate([m.Qm, m.Tm]))) == {0, 1, 2}


def test_a_still_window_holds_every_channel_of_the_set_on_its_first_pose():
    """`still`: every channel the set keys (the crowd's bob and heads, the stars, the lamps, the curtains...) shows the
    window's first step (241 / 12, written 20.0833) on every step inside it and its own curve again ON `to` (248 / 12);
    outside the window nothing changes."""
    with pytest.raises(PT.TheatreError):
        PT.options(dict(SPEC, still=[[5.0, 4.0]]))
    o = PT.options(dict(SPEC, cafe={"stage": STAGE}, still=[[20.0833, 20.6667]]))
    lay, cafe = PT.scene(o)
    _k, times, _i = PT.key_times(1, 3101, 361, 60.0, o["step"], o["step_from"])
    shown = PT.held(o, times)
    k = np.round(times * 12.0).astype(int)
    inside = (k >= 241) & (k < 248)
    assert inside.sum() == 7 and np.allclose(shown[inside], 241 / 12) and np.allclose(shown[~inside], times[~inside])
    held, _h, _f = PC.motion(o, lay, cafe, shown)
    free, _h2, _f2 = PC.motion(o, lay, cafe, times)
    moving = 0
    for c, f in zip(held, free):
        first = f.values[np.flatnonzero(k == 241)[0]]
        assert np.allclose(c.values[inside], first) and np.allclose(c.values[~inside], f.values[~inside])
        moving += np.ptp(f.values[inside]) > 1e-6
    assert moving > 10                                    # the crowd and the stars were moving there
