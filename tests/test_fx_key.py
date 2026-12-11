"""Colour keys pushed too far (mkmmd.core.colorkey: the entries checked, the tolerance over time, a stem's loudness;
mkmmd.colorkey: what shows through, each plane at its own tolerance, crushed steps, the trail of the frames before, the
figure kept clean) on synthetic frames."""
import numpy as np
import pytest

from mkmmd import framefx as FF
from mkmmd.core import colorkey as CK
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
DAWN = PAL.get("rose-pine-dawn")
W, H = 64, 36
CREAM = (0.98, 0.96, 0.93)
PLUM = (0.34, 0.32, 0.47)
GREEN = (0.1, 0.6, 0.3)


def entries(*specs):
    proj = {"project": {"duration": 4.0}, "output": [{"name": "o", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}], "fx": list(specs)}
    return TR.plan(proj, FPS, F0, DAWN)["fx"]


def key(**kw):
    return {"kind": "key", "from": 0.0, "to": 4.0, "color": list(CREAM), "back": list(GREEN), "soft": 0.0, **kw}


def runner(fxs, frames=None, figure=None, stem=None, hits=None, bare=None):
    return FF.FrameFx(fxs, (W, H), fps=FPS, frame0=F0, frame_of=lambda g: (frames or {}).get(g),
                      point_of=None, figure_of=figure, stem_of=stem, hits=hits, bare_of=bare)


def flat(colour):
    return np.full((H, W, 3), colour, np.float32)


def halves():
    """Cream on the left, plum on the right."""
    img = flat(CREAM)
    img[:, W // 2:] = PLUM
    return img


def test_mk_look_renders_the_opening_point_on_every_frame_a_trail_keys_again():
    proj = {"project": {"duration": 4.0}, "output": [{"name": "o", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}],
            "fx": [key(burn=2, spread=0.5, center={"point": "obj('o').loc"})]}
    point = {"kind": "point", "key": "x0", "expr": "obj('o').loc", "shot": "a"}
    reads = TR.fx_frames(TR.plan(proj, FPS, F0, DAWN), [F0 + 30])
    assert point in reads[F0 + 29] and point in reads[F0 + 28]


def test_the_key_colour_shows_what_lies_behind_and_the_rest_stays_exactly():
    fx = entries(key(tolerance=0.05, gain=[1.0, 1.0, 1.0]))
    out = runner(fx).frame(F0 + 3, halves())
    assert np.allclose(out[:, : W // 2], GREEN, atol=1e-6)
    assert np.array_equal(out[:, W // 2:], halves()[:, W // 2:])


def test_each_plane_keys_at_its_own_tolerance_so_the_edge_comes_apart_in_fringes():
    near = np.array(CREAM, np.float32) * 0.9                      # 0.06 or so from the key colour
    d = float(np.sqrt(np.sum((near - CREAM) ** 2) / 3.0))
    fx = entries(key(tolerance=d, split=0.02))                    # red keys at d + 0.02, blue at d - 0.02
    out = runner(fx).frame(F0 + 3, flat(near))[0, 0]
    assert out[0] == pytest.approx(GREEN[0]) and out[1] == pytest.approx(GREEN[1])  # red and green keyed
    assert out[2] == pytest.approx(near[2])                       # blue kept: a fringe of its own colour


def test_bands_crush_the_soft_edge_of_the_key_into_hard_steps():
    from mkmmd import colorkey as CKF
    d = np.linspace(0.0, 0.4, 41, dtype=np.float32)[None, :]
    a = CKF.matte(d, 0.1, 0.2, [0.0, 0.0, 0.0], 2)[..., 0]
    assert set(np.round(a.ravel(), 6)) == {0.0, 0.5, 1.0}
    smooth = CKF.matte(d, 0.1, 0.2, [0.0, 0.0, 0.0], 0)[..., 0]
    assert len(set(np.round(smooth.ravel(), 6))) > 10


def test_a_burn_keeps_the_key_of_the_frames_before_fading_with_their_age():
    before = flat(PLUM)
    before[:, :8] = CREAM                                         # the key colour was on the left two frames ago
    now = flat(PLUM)
    fx = entries(key(tolerance=0.05, burn=2, fade=0.5))
    f = F0 + 10
    out = runner(fx, frames={f - 1: flat(PLUM), f - 2: before}).frame(f, now)
    expect = np.array(PLUM) + (np.array(GREEN) - np.array(PLUM)) * 0.25   # two frames back: fade ** 2
    assert np.allclose(out[:, :8], expect, atol=2.5 / 255)
    assert np.array_equal(out[:, 8:], now[:, 8:])


def test_a_ground_mask_leaves_the_figure_exactly_as_it_was_though_it_wears_the_key_colour():
    cov = np.zeros((H, W), np.float32)
    cov[10:20, 10:20] = 1.0
    fx = entries(key(tolerance=0.05, mask="ground", objects="Rin*"))
    img = flat(CREAM)
    out = runner(fx, figure=lambda k, g: cov).frame(F0 + 3, img)
    assert np.array_equal(out[10:20, 10:20], img[10:20, 10:20])
    assert np.allclose(out[0, 0], GREEN, atol=1e-6)


def test_a_block_half_covered_by_a_kept_figure_keys_its_other_half():
    img = flat(CREAM)
    img[:, :20] = PLUM                                            # the figure: its edge half way across a block
    cov = np.zeros((H, W), np.float32)
    cov[:, :20] = 1.0
    fx = entries(key(tolerance=0.02, block=240, mask="ground", objects="Rin*"))   # 8 px blocks at 36 px tall
    out = runner(fx, figure=lambda k, g: cov).frame(F0 + 3, img)
    assert keyed_by(out)[:, 20:].all()                            # the key runs right up to the figure's outline
    assert np.array_equal(out[:, :20], img[:, :20])               # and the figure is exactly as it was


def test_round_a_kept_figure_its_shadow_on_the_key_colour_keys_and_its_own_colour_never_does():
    w, h = 540, 960                                               # the look's lift and shadow a few px at this size
    img = np.full((h, w, 3), CREAM, np.float32)
    img[100:800, :200] = PLUM                                     # the figure as the cut-out look draws it ...
    img[108:808, 200:204] = np.asarray(CREAM, np.float32) * 0.75  # ... its shadow on the paper, off down and right
    cov = np.zeros((h, w), np.float32)
    cov[100:800, :198] = 1.0                                      # and its layer, 2 px short of its drawn edge
    proj = {"project": {"duration": 4.0}, "output": [{"name": "o", "size": [w, h]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}],
            "fx": [key(tolerance=0.02, block=14, mask="ground", objects="Rin*")]}
    run = FF.FrameFx(TR.plan(proj, FPS, F0, DAWN)["fx"], (w, h), fps=FPS, frame0=F0, frame_of=lambda g: None,
                     point_of=None, figure_of=lambda k, g: cov)
    out = run.frame(F0 + 3, img)
    assert np.array_equal(out[100:800, :200], img[100:800, :200])   # all of it as drawn, its layer and past it
    assert keyed_by(out)[108:808, 200:].all() and keyed_by(out)[:100].all()   # its shadow is the paper's


def test_the_key_widens_with_a_stem_s_loudness_and_on_the_hits():
    sr, n = 1000, 4000                                            # a stem silent for 2 s, then steadily loud
    x = np.zeros(n, np.float32)
    x[2000:] = 0.5
    fx = entries(key(tolerance=0.1, follow={"stem": "vocals", "amount": 0.3, "smooth": 0.0}))[0]
    r = runner([fx], stem=lambda tl, stem: (x, sr, 0.0))
    assert r.key_tolerance(fx, F0 + 15) == pytest.approx(0.1)     # 0.5 s: silent
    assert r.key_tolerance(fx, F0 + 90) == pytest.approx(0.4)     # 3 s: loud
    pumped = entries(key(tolerance=0.1, pump=0.2, decay=0.2, times=[1.0]))[0]
    p = runner([pumped])
    assert p.key_tolerance(pumped, F0 + 27) == pytest.approx(0.1)  # 0.9 s, before the hit
    assert p.key_tolerance(pumped, F0 + 31) > 0.25                 # just after it


def test_levels_run_from_a_stem_s_quiet_to_its_loud_passages():
    x = np.concatenate([np.zeros(3000), np.ones(3000)]).astype(np.float32)
    lv = CK.levels(x, 1000, 0.0, 0.0, 6.0, 10, 0.0, 24.0)
    assert lv.shape == (60,) and lv[:25].max() == 0.0 and lv[35:].min() == 1.0


def test_with_a_spread_the_key_opens_from_its_centre_as_far_as_the_tolerance_reaches():
    fx = entries(key(tolerance=0.3, spread=1.0, center=[0.25, 0.5]))
    out = runner(fx).frame(F0 + 3, flat(CREAM))
    cx, cy = 0.25 * W - 0.5, 0.5 * H - 0.5
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - cx, yy - cy) / H                             # frame heights from the centre
    keyed = np.all(np.abs(out - GREEN) < 1e-6, axis=-1)
    assert keyed[r < 0.28].all() and not keyed[r > 0.32].any()    # a disc of 0.3 / spread frame heights


def keyed_by(out, back=GREEN):
    return np.all(np.abs(out - np.asarray(back, np.float32)) < 1e-6, axis=-1)


def test_a_front_s_reach_carries_the_key_out_on_its_keys_and_back_in_on_them():
    opening = entries(key(tolerance=0.3, spread=3.0, center=[0.25, 0.5], reach=[[0.0, 0.0], [2.0, 0.5]]))
    shutting = entries(key(tolerance=0.3, spread=3.0, center=[0.25, 0.5], reach=[[0.0, 0.5], [2.0, 0.0]]))
    out = runner(opening).frame(F0 + 30, flat(CREAM))               # 1 s: the front 0.25 frame heights out
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - (0.25 * W - 0.5), yy - (0.5 * H - 0.5)) / H
    k = keyed_by(out)
    assert k[r < 0.33].all() and not k[r > 0.37].any()            # 0.25 + 0.3 / spread
    assert np.array_equal(runner(shutting).frame(F0 + 30, flat(CREAM)), out)   # run backwards: the same frame


def test_an_aimed_front_keys_a_wedge_toward_its_target_its_tip_where_its_reach_says():
    fx = entries(key(tolerance=0.3, spread=30.0, center=[0.1, 0.5], target=[0.9, 0.5], angle=40.0,
                     reach=[[0.0, 0.0], [2.0, 1.0]]))
    k = keyed_by(runner(fx).frame(F0 + 30, flat(CREAM)))           # half way: the tip at x = 0.5 W
    assert k[17, 8:30].all() and not k[:, 33:].any()
    assert not k[17, :4].any() and not k[:6, 6].any()              # nothing behind its apex or off its sides


def test_a_front_from_the_top_keys_the_figure_alone_from_the_top_down():
    cov = np.zeros((H, W), np.float32)
    cov[:, 20:23] = 1.0                                           # a thread down the frame
    fx = entries(key(tolerance=2.0, spread=60.0, edge="top", reach=[[0.0, 0.0], [2.0, 1.0]], mask="figure",
                     objects="thread*"))
    img = flat(PLUM)
    k = keyed_by(runner(fx, figure=lambda key_, g: cov).frame(F0 + 30, img))
    assert k[:17, 20:23].all() and not k[19:].any() and not k[:, :20].any() and not k[:, 23:].any()


def test_the_key_colour_steps_on_its_keys_travels_into_the_next_and_is_picked_from_the_picture():
    fx = entries(key(tolerance=0.05, color=[{"t": 0.0, "color": list(CREAM)}, {"t": 1.0, "color": list(PLUM)},
                                            {"t": 3.0, "color": list(CREAM), "travel": 1.0}]))[0]
    r = runner([fx])
    assert keyed_by(r.frame(F0 + 29, halves()))[:, : W // 2].all()           # cream until 1 s
    on = keyed_by(r.frame(F0 + 30, halves()))                                 # plum on it
    assert on[:, W // 2:].all() and not on[:, : W // 2].any()
    half = CK.color_at(fx, 2.5, lambda j: r.key_pick(fx, j))                  # half way back to cream
    assert np.allclose(half, (np.asarray(PLUM) + np.asarray(CREAM)) / 2.0, atol=1e-6)
    picked = entries(key(tolerance=0.05, color={"pick": [0.75, 0.5]}))
    out = runner(picked, frames={F0: halves()}).frame(F0 + 3, halves())       # read off the cut's frame at 0 s
    assert keyed_by(out)[:, W // 2:].all() and not keyed_by(out)[:, : W // 2].any()


def test_blocks_read_the_chroma_as_4_2_0_and_the_ember_burns_just_ahead_of_the_hole():
    img = flat(CREAM)
    img[:, :, 2] = np.linspace(0.6, 1.0, W, dtype=np.float32)[None, :]  # its blue drifting across
    fx = entries(key(tolerance=0.02, space="chroma", block=120, color=[0.98, 0.96, 0.8]))[0]   # 4 px at 36 px tall
    a = runner([fx]).key_mattes(fx, F0 + 3, img, fx["color"])[0][..., 0]
    blocks = a.reshape(H // 4, 4, W // 4, 4)
    assert np.array_equal(blocks.min(axis=(1, 3)), blocks.max(axis=(1, 3))) and 0 < a.mean() < 1
    burning = entries(key(tolerance=0.3, spread=3.0, center=[0.25, 0.5], reach=[[0.0, 0.25]],
                          ember={"colors": ["gold"], "width": 0.1, "glow": 0.0}))
    out = runner(burning).frame(F0 + 3, flat(CREAM))
    gold = np.asarray(FX._colour("gold", DAWN, "gold"), np.float32)
    row = out[17]                                                 # the hole's edge at x = 0.25 W + 0.35 H = 28.6 px
    assert np.abs(row[29] - gold).sum() < np.abs(row[29] - np.asarray(CREAM)).sum()   # just ahead: burning
    assert np.allclose(row[45:], CREAM, atol=1e-6)                # far ahead: the paper as it was


def test_the_ember_burns_round_an_opening_not_round_specks_and_at_a_wedge_s_tip_not_along_its_sides():
    near = tuple(c + 0.06 for c in PLUM)                          # a real picture: all of it but keying
    img = flat(near)
    img[10:26, 4:20] = PLUM                                       # an opening
    img[5, 50] = img[30, 40] = PLUM                               # and specks far from it
    gold = np.asarray(FX._colour("gold", DAWN, "gold"), np.float32)
    fx = entries(key(color=list(PLUM), tolerance=0.05, ember={"colors": ["gold"], "width": 0.1, "glow": 0.0}))
    out = runner(fx).frame(F0 + 3, img)
    assert np.abs(out[17, 20] - gold).sum() < np.abs(out[17, 20] - np.asarray(near)).sum()   # the opening's edge burns
    for y, x in ((5, 51), (6, 50), (30, 41), (29, 40)):
        assert np.allclose(out[y, x], near, atol=1e-6)            # round a speck nothing
    wedge = entries(key(tolerance=0.3, spread=30.0, center=[0.1, 0.5], target=[0.9, 0.5], angle=40.0,
                        reach=[[0.0, 0.0], [2.0, 1.0]], ember={"colors": ["gold"], "width": 0.1, "glow": 0.0}))
    out = runner(wedge).frame(F0 + 30, flat(CREAM))               # its tip half way: x = 31.5 px
    assert np.abs(out[17, 33] - gold).sum() < np.abs(out[17, 33] - np.asarray(CREAM)).sum()   # just ahead of its tip
    assert np.allclose(out[23, 15], CREAM, atol=1e-6) and np.allclose(out[11, 15], CREAM, atol=1e-6)   # its sides


def test_noise_is_redrawn_on_its_steps_and_a_frame_is_the_same_in_any_order():
    fx = entries(key(tolerance=0.3, spread=3.0, center=[0.25, 0.5], noise={"amount": 0.2, "size": 4.0, "rate": 6.0}))
    a, b = runner(fx), runner(fx)
    first = [a.frame(g, flat(CREAM)) for g in (F0 + 30, F0 + 31, F0 + 35)]   # 6.0, 6.2: one drawing; 7.0 the next
    later = [b.frame(g, flat(CREAM)) for g in (F0 + 35, F0 + 31, F0 + 30)][::-1]
    assert all(np.array_equal(x, y) for x, y in zip(first, later))
    assert np.array_equal(first[0], first[1]) and not np.array_equal(first[1], first[2])


def test_a_mended_thread_is_filled_in_from_round_it_as_a_wire_is_taken_out():
    cov = np.zeros((H, W), np.float32)
    cov[:, 20:22] = 0.4                                           # a thread down the cream half, thin: half covered
    img = halves()
    img[:, 20:22] = (0.1, 0.1, 0.1)
    fx = entries(key(back=None, mend=True, tolerance=2.0, mask="figure", objects="thread*"))
    out = runner(fx, frames={F0 + 3: img}, figure=lambda key_, g: cov, bare=lambda key_, g: halves()).frame(F0 + 3, img)
    assert np.allclose(out[:, 20:22], CREAM, atol=4.0 / 255.0)    # the cream round it, where the thread was
    assert np.array_equal(out[:, 24:], img[:, 24:])
    w, h = 360, 640                                               # the look draws a thread lifted, its shadow cast off it
    cov = np.zeros((h, w), np.float32)
    cov[:, 100:102] = 0.4                                         # its own layer: where the thread is
    bare = np.full((h, w, 3), CREAM, np.float32)
    img = bare.copy()
    img[:, 100:102] = PLUM
    img[:, 103:105] = (0.6, 0.58, 0.55)                           # and the line one sees: its shadow, the look's offset off
    proj = {"project": {"duration": 4.0}, "output": [{"name": "o", "size": [w, h]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}],
            "fx": [key(back=None, mend=True, tolerance=2.0, mask="figure", objects="thread*")]}
    run = FF.FrameFx(TR.plan(proj, FPS, F0, DAWN)["fx"], (w, h), fps=FPS, frame0=F0, frame_of=lambda g: img,
                     point_of=None, figure_of=lambda key_, g: cov, bare_of=lambda key_, g: bare)
    assert np.allclose(run.frame(F0 + 3, img)[:, 98:108], CREAM, atol=4.0 / 255.0)


def test_a_mend_leaves_a_pixel_alone_where_something_stands_in_front_of_its_figure():
    cov = np.zeros((H, W), np.float32)
    cov[:, 30:32] = 1.0                                           # the thread's layer: its objects alone, all the way
    bare = flat(CREAM)                                            # the frame without the thread ...
    bare[18:, 20:44] = (0.92, 0.6, 0.55)                          # ... her face, in front of the thread's lower half
    img = bare.copy()
    img[:18, 30:32] = PLUM                                        # the thread where it is seen, above her
    fx = entries(key(back=None, mend=True, tolerance=2.0, mask="figure", objects="thread*"))
    out = runner(fx, frames={F0 + 3: img}, figure=lambda key_, g: cov, bare=lambda key_, g: bare).frame(F0 + 3, img)
    assert np.allclose(out[:12, 30:32], CREAM, atol=4.0 / 255.0)  # mended where it is seen
    assert np.array_equal(out[18:], img[18:])                     # her face where it runs behind her: untouched
    plan = TR.plan({"project": {"duration": 4.0}, "output": [{"name": "o", "size": [W, H]}],
                    "shot": [{"name": "a", "from": 0.0, "to": 4.0}], "fx": [key(back=None, mend=True, mask="figure",
                                                                                objects="thread*")]}, FPS, F0, DAWN)
    bare_item = {"kind": "bare", "shot": "a", "key": CK.bare(plan["fx"][0])[0], "hide": ["thread*"]}
    assert all(bare_item in TR.demands(plan)[f] for f in range(F0, F0 + 120))   # mk render draws it on every frame


def test_a_key_shows_a_named_sky_which_is_then_drawn_through_its_keys_alone():
    sky = {"kind": "sky", "name": "night", "from": 0.0, "to": 4.0, "clips": [{"t": 0.0, "paper": True}]}
    fxs = entries(sky, key(tolerance=0.05, back=None, sky="night"))
    r = runner(fxs)
    out = r.frame(F0 + 3, halves())
    assert np.array_equal(out[:, W // 2:], halves()[:, W // 2:])  # the sky draws nothing by itself
    assert np.allclose(out[:, : W // 2], r.sky_picture(fxs[0], F0 + 3)[:, : W // 2], atol=1e-6)


def test_mkr_post_leaves_an_unported_key_whole_to_the_cpu():
    """A grown key (KeyFx._key_grown) goes to mkr-post (tests/test_gpu_keygrown.py) but for what it does not draw
    (mkmmd.core.colorkey.unported): colours that move under a burn's trail, blocks round a figure a ground mask keeps on
    a burn's trail frames (on the frame itself mkr-post reads them, `round`)."""
    from types import SimpleNamespace
    from mkmmd.gpufx import key as GK
    plain = entries(key(spread=1.0, center=[0.5, 0.5]))[0]
    assert not CK.grown(plain) and not CK.unported(plain)
    for grown in ({"block": 8}, {"noise": True}, {"ember": True}, {"spread": 1.0, "edge": "top"},
                  {"block": 8, "mask": "ground", "objects": "a*"}):
        fx = entries(key(**grown))[0]
        assert CK.grown(fx) and not CK.unported(fx)
    for unported in ({"color": [{"t": 0.0, "color": "rose"}, {"t": 1.0, "color": "gold"}], "burn": 2},
                     {"block": 8, "mask": "ground", "objects": "a*", "burn": 2}):
        fx = entries(key(**unported))[0]
        r = runner([fx])
        r.paths = SimpleNamespace(scratch=".")
        assert CK.grown(fx) and CK.unported(fx) and GK.ops(r, fx, F0 + 3) is None


@pytest.mark.parametrize("bad, says", [
    ({"back": None}, "give one of"),
    ({"clip": "x.mp4"}, "not clip and back"),
    ({"pump": 0.2}, "give `times` or a `lane`"),
    ({"times": [1.0]}, "give the `pump`"),
    ({"rate": 2.0}, "are a clip's"),
    ({"follow": {"stem": "kazoo"}}, "follow stem"),
    ({"center": [0.5, 0.5]}, "give the spread"),
    ({"edge": "top"}, "give the spread"),
    ({"spread": 1.0, "edge": "top", "center": [0.5, 0.5]}, "leave out center"),
    ({"spread": 1.0, "angle": 20.0}, "give the target"),
    ({"color": {"pick": [0.5, 0.5], "at": 9.0}}, "outside the key's span"),
    ({"color": [{"t": 0.0, "color": "rose", "pick": [0.5, 0.5]}]}, "one of them"),
    ({"view": {"height": 1.0}}, "are a clip's"),
    ({"back": None, "sky": ""}, "the `name` of"),
    ({"back": None, "mend": True}, "give mask"),
    ({"back": None, "mend": True, "mask": "figure", "objects": "thread*", "spread": 1.0, "outline": True,
      "reach": 0.1}, "mkr-post alone"),
])
def test_a_key_that_cannot_be_drawn_is_refused_with_a_reason(bad, says):
    with pytest.raises(TR.TransitionError, match=says):
        entries(key(**bad))
