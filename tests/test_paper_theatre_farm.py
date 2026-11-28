"""The paper theatre's farm (mkmmd.core.paper_theatre_farm and its meshes in paper_theatre_parts, no bpy): a theatre
without it is left alone, every piece is its own paper far enough from the others for a colour key, the lawn is plain
from above with her profile over its front rows, the window lights and the sun pops up on their times, the stars and
the moon fly out and are still again by the clip's end, the slider rides every frame where the tightest framing wants
it, and every piece is a closed solid."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.sets import paper_theatre_parts as P
from mkmmd.core import palette as PAL
from mkmmd.core import paper_theatre as PT
from mkmmd.core import paper_theatre_cafe as PC
from mkmmd.core import paper_theatre_farm as PF

DAWN = PAL.PALETTES["rose-pine-dawn"]
FARM = {"window": [[12.13, 0.0], [12.23, 1.0]], "sun": {"pops": 13.54, "sets": 29.5}, "fly": [15.79, 31.4],
        "slider": [[0.0, 0.0], [24.2, 0.3], [31.4, 1.0], [32.6, 0.0]]}
SPEC = {"name": "theatre", "kind": "paper_theatre", "step": 12, "farm": FARM}


def _scene(**kw):
    o = PT.options(dict(SPEC, **kw))
    lay, farm = PT.scene(o)
    return o, lay, farm


def _held(o, t):
    """The clip second of the set's held step that shows clip second t (60 fps, frame0 361)."""
    _keys, times, _ = PT.key_times(1, 2400, 361, 60.0, o["step"], o["step_from"])
    shown = (np.round(times * 60.0) + 361).astype(int)
    return float(times[np.searchsorted(shown, 361 + round(t * 60.0), side="right") - 1])


def _channels(o, lay, farm, t):
    ch, hidden, _flips = PF.motion(o, lay, farm, np.atleast_1d(np.asarray(t, float)))
    return {(c.object, c.path, c.index): c.values for c in ch}, hidden


def test_a_theatre_without_the_farm_is_left_alone_and_the_farm_is_a_dressing_of_its_own():
    n = len(PT.ROLES) + len(PT.POND_ROLES) + len(PT.CAFE_ROLES)    # the pond's and the café's material indices stay
    assert PT.MATS[:n] == tuple(PT.ROLES) + tuple(PT.POND_ROLES) + tuple(PT.CAFE_ROLES)
    plain = PT.options({"name": "t", "kind": "paper_theatre"})
    lay, extra = PT.scene(plain)
    assert extra is None and lay is PT.layout(2.2, 3.2, 2.35, 1) and set(PT.colours(plain, DAWN)) == set(PT.ROLES)
    cafe = PT.options({"name": "t", "kind": "paper_theatre", "cafe": True})
    assert PT.scene(cafe)[0] is PC.scene(cafe)[0]
    for bad in ({"farm": {"barn": 1}}, {"farm": {"window": [[2.0, 0.0], [1.0, 1.0]]}}, {"farm": {"window": [[1, 2]]}},
                {"farm": {"fly": [15.79, 15.9]}}, {"farm": {"sun": {"pops": 13.0, "sets": 12.0}}},
                {"farm": {"slider": {"x": 0.3}}}, {"farm": {"slider": {"z": [1.0, 1.05]}}},
                {"farm": True, "cafe": True}, {"farm": True, "pond": True}, {"farm": True, "arrive": 0.0}):
        with pytest.raises(PT.TheatreError):
            PT.options(dict(SPEC, **bad))
    o, lay, farm = _scene(colors={"barn": "pine"})
    c = PT.colours(o, DAWN)
    assert c["barn"] == pytest.approx(PAL.srgb(DAWN["pine"])) and c["night"] == pytest.approx(PAL.srgb(DAWN["text"]))
    names = {p.name for p in lay.statics}
    assert not {"grass", "grass_back", "hills_back", "hills_front"} & names
    assert {h.name for h in lay.hangs} == {"moon", "star1", "star2", "star3", "star4", "star5"}
    assert set(PT.card("theatre", o, lay, farm)["objects"]) >= {"theatre_tab", "theatre_slider_knob", "theatre_window"}


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / math.sqrt(3.0))


def test_every_piece_is_its_own_paper_far_enough_from_the_others_for_a_key():
    """The three the cut keys (the night, the lawn, the hills) stand 0.1 (RGB over sqrt 3) from every other piece of
    the farm and the theatre's front; the farm's pieces stand 0.06 apart; the hills' papers are one family a key can
    take together (within 0.17)."""
    o, _lay, _farm = _scene()
    c = PT.colours(o, DAWN)
    hills, lawn = ("hill1", "hill2", "hill3", "field"), ("lawn", "blade", "blade2")
    front = ("proscenium", "trim", "curtain", "gilt", "cardboard")
    pieces = ("night", "lawn", "hill2", "barn", "window", "window_lit", "silo", "pump", "wheel", "canopy", "trunk",
              "fence", "sun", "sun_rays", "star", "moon", "tab")
    others = set(PT.FARM_ROLES) | set(front) | {"night", "star", "moon", "sun", "sun_rays", "tab", "ink"}
    for family in (hills, lawn, ("night",)):
        for r in family:
            for s in others - set(family) - {"slider", "daisy", "daisy_eye"}:
                assert _d(c[r], c[s]) >= 0.1, (r, s)
    for i, a in enumerate(pieces):
        for b in pieces[i + 1:]:
            assert _d(c[a], c[b]) >= 0.06, (a, b)
    assert max(_d(c[a], c[b]) for a in hills for b in hills) < 0.17


def test_the_lawn_is_plain_from_above_and_her_profile_reads_over_its_front_rows():
    """The floor is the lawn's paper without pencil; what lies on it lies flat and off where she lies (along X, her
    hips over (0, -0.35)) and where she stands; the rows in front of her stay under the line from a camera 0.55 m up
    and 4.2 m out to her side 8 cm up; the rows behind stand clear of her feet at the mic."""
    _o, lay, farm = _scene()
    floor = next(p for p in lay.statics if p.name == "floor")
    assert floor.plates[0].role == "lawn" and "pencil_floor" not in floor.special
    bits = next(p for p in lay.statics if p.name == "lawn_bits")
    for p in bits.plates:
        R, t = p.frame
        V = np.stack([p.outline[:, 0], np.full(len(p.outline), p.y), p.outline[:, 1]], 1) @ np.asarray(R).T + t
        assert V[:, 2].max() < 0.006
        lying = (V[:, 0] > -0.9) & (V[:, 0] < 0.8) & (np.abs(V[:, 1] + 0.35) < 0.24)
        standing = (np.abs(V[:, 0]) < 0.16) & (np.abs(V[:, 1]) < 0.14)
        assert not (lying | standing).any()
    for r in farm.rows:
        if r.y < 0.0:
            assert r.y < -0.6 and r.top + PF.SWAY[0] < 0.55 - (0.55 - 0.08) * (r.y + 4.2) / (-0.55 + 4.2)
        else:
            assert r.y > 0.15


def test_the_window_lights_and_the_sun_pops_up_on_their_times():
    o, lay, farm = _scene()
    t = np.array([_held(o, 12.0), _held(o, 12.23), _held(o, 13.4), _held(o, 13.54), _held(o, 20.0), _held(o, 32.0)])
    val, _hidden = _channels(o, lay, farm, t)
    x = val[("window", "location", 0)]
    assert x[0] == pytest.approx(farm.window_at[0]) and x[1] == pytest.approx(farm.window_at[0] - farm.window_shift)
    z = val[("sun", "location", 2)]
    assert z[2] == pytest.approx(farm.sun_down) and z[3] == pytest.approx(farm.sun_up, abs=0.07)
    assert z[4] == pytest.approx(farm.sun_up, abs=0.002) and z[5] == pytest.approx(farm.sun_down, abs=0.002)
    assert np.allclose(val[("tab", "location", 2)], z - PF.SUN["tab"])
    back = next(p for p in lay.statics if p.name == "hills3").plates[0].outline      # down, the rays under the ridge
    rr = 1.7 * PF.SUN["r"]
    xs = np.linspace(farm.sun_x - rr, farm.sun_x + rr, 81)
    top = farm.sun_down + np.sqrt(np.maximum(rr * rr - (xs - farm.sun_x) ** 2, 0.0))
    assert (top < PF.hill_height(back, xs) - 0.05).all()
    wheel = val[("wheel", "rotation_euler", 1)]
    assert wheel[4] - wheel[0] == pytest.approx(2.0 * math.pi * PF.WHEEL_RPM / 60.0 * (t[4] - t[0]))


def test_the_stars_and_the_moon_fly_out_and_hang_still_again_by_the_end():
    o, lay, farm = _scene()
    first, last = 0.0, 32.6 - 1.0 / 60.0
    t = np.array([_held(o, first), _held(o, 16.3), _held(o, 31.0), _held(o, last)])
    val, hidden = _channels(o, lay, farm, t)
    for h in lay.hangs:
        assert hidden[h.name].tolist() == [False, True, True, False], h.name
        length = -val[(h.name, "location", 2)]
        assert length[0] == pytest.approx(h.length) and length[3] == pytest.approx(h.length, abs=0.002)
        for key in ((h.name + "_hang", "rotation_euler", 1), (h.name + "_hang", "rotation_euler", 0),
                    (h.name, "rotation_euler", 2)):
            assert abs(val[key][0]) < 1e-9 and math.degrees(abs(val[key][3])) < 0.25, key
    za = lay.anchor                                         # out of sight up there: over the valance from in front
    assert za > lay.height + 1.5 and all(abs(h.anchor[1]) > PT.KEEP_OUT[1] for h in lay.hangs)


def test_the_slider_rides_every_frame_where_the_tightest_framing_wants_it():
    """Its knob is keyed on every frame (not on the set's steps), 0 at the top of the slot, 1 at its bottom; with
    the defaults, through the tightest framing (she 0.5 of a 9:16 frame from 5 m, lens 60), the knob's middle is about
    10 % of the width in from the left, the slot 38 % .. 62 % of the height, the knob 2.5 % of it; its place moves
    with `slider.x` and `slider.z`."""
    o, lay, farm = _scene()
    frames = np.arange(1981, 2260)                          # 27.0 .. 31.6 s, every frame
    ch = PF.slider_channels(o, farm, (frames - 361) / 60.0)
    z = ch[0].values
    assert len(np.unique(np.round(z, 6))) > 200            # it moves on every frame
    top, bottom = farm.knob_travel
    assert z.max() <= top + 1e-9 and z.min() == pytest.approx(bottom)
    assert PF.slider_channels(o, farm, np.array([0.0]))[0].values[0] == pytest.approx(top)
    cam, look, f = np.array([0.0, -5.0, 1.2]), np.array([0.0, 0.0, 1.15]), 60.0

    def frame_xy(p):                                        # (x from the left, y from the top) as shares of the frame
        fwd = (look - cam) / np.linalg.norm(look - cam)
        right = np.cross(fwd, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        q = np.asarray(p, float) - cam
        hh = 18.0 / f
        return 0.5 + 0.5 * (q @ right) / (q @ fwd) / (hh * 9 / 16), 0.5 - 0.5 * (q @ up) / (q @ fwd) / hh
    kx, ky = frame_xy(farm.knob_at)
    assert kx == pytest.approx(0.1, abs=0.015)
    z0, z1 = farm.slider[1]
    assert frame_xy((farm.knob_at[0], PF.SLIDER_Y, z1))[1] == pytest.approx(0.38, abs=0.015)
    assert frame_xy((farm.knob_at[0], PF.SLIDER_Y, z0))[1] == pytest.approx(0.62, abs=0.015)
    k = frame_xy((farm.knob_at[0], PF.SLIDER_Y, top + 0.5 * farm.slider[2]))[1] - \
        frame_xy((farm.knob_at[0], PF.SLIDER_Y, top - 0.5 * farm.slider[2]))[1]
    assert abs(k) == pytest.approx(0.025, abs=0.004)
    o2, _lay2, farm2 = _scene(farm=dict(FARM, slider={"keys": FARM["slider"], "x": -0.7, "z": [1.0, 1.6]}))
    assert farm2.knob_at[0] == -0.7 and farm2.knob_travel[0] == pytest.approx(1.6 - 0.5 * farm2.slider[2])


def test_every_farm_piece_is_a_closed_outward_solid():
    _o, lay, farm = _scene()
    for part in lay.statics:
        if part.name in ("floor", "base", "sky"):
            continue
        m = P.part_mesh(part, P.seed_of(1, part.name))
        assert m.is_closed() and m.volume() > 0, part.name
    for h in lay.hangs:
        m = P.part_mesh(h.part, 1)
        assert m.is_closed() and m.volume() > 0, h.name
    row = farm.rows[0]
    m = P.part_mesh(row.part, 1)
    off = PF.sway_offsets(row, m.V)
    assert off.shape == m.V.shape and off[m.V[:, 2] < 0.001, 0].max() < 1e-4 and off[:, 0].max() == pytest.approx(row.amp,
                                                                                                           rel=0.05)
