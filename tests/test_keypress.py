import pytest

from mkmmd.core import fingers as FG
from mkmmd.core import keypress as KP


def _down_at(keys, t):
    """The fingers curled past the relaxed shape in the key at clip second t."""
    base = FG.curls("relaxed")
    shape = next(s for k, s in keys if abs(k - t) < 1e-9)
    return {f for f in base if shape[f][0] > base[f][0] + 1e-9}


def test_a_press_lands_on_the_step_that_holds_it_and_the_step_before_holds_the_hand_up():
    keys = KP.finger_keys("relaxed", {"down": [["index", 1.03, 1.30]], "deg": {"index": [18, 12, 6]}})
    times = [t for t, _ in keys]
    assert times == pytest.approx([11 / 12, 1.0, 14 / 12, 15 / 12])
    assert _down_at(keys, 11 / 12) == set()
    assert _down_at(keys, 1.0) == {"index"}                 # ON the step holding 1.03, never the one after
    assert _down_at(keys, 14 / 12) == {"index"}
    assert _down_at(keys, 15 / 12) == set()                 # up ON the step holding the release
    down = dict((round(t, 6), s) for t, s in keys)[1.0]
    assert down["index"] == pytest.approx([14 + 18, 22 + 12, 14 + 6])
    assert down["middle"] == pytest.approx(list(FG.curls("relaxed")["middle"]))


def test_a_press_shorter_than_a_step_is_still_drawn_and_a_held_finger_stays_down_under_others():
    keys = KP.finger_keys("relaxed", {"down": [["little", 0.5, 2.0], ["index", 1.01, 1.02]],
                                      "steps": {"fps": 12, "from": 0.0}})
    assert _down_at(keys, 1.0) == {"little", "index"}
    assert _down_at(keys, 13 / 12) == {"little"}            # the tap held one step, the run key all along


def test_a_release_and_the_next_press_on_one_step_lift_the_finger_for_the_step_before():
    n = KP.normalize({"down": [["thumb", 0.0, 0.5], ["thumb", 0.51, 0.7], ["ring", 0.0, 0.1], ["ring", 0.12, 0.3]]})
    sp = KP.spans(n)
    assert sp["thumb"] == [(0, 5), (6, 8)]                  # released ON step 5, pressed again ON step 6
    assert sp["ring"] == [(0, 3)]                           # no step between to lift in: down through both


def test_steps_grid_from_another_origin():
    keys = KP.finger_keys("relaxed", {"down": [["middle", 2.0, 2.2]], "steps": {"fps": 12, "from": 0.04}})
    assert _down_at(keys, 0.04 + 23 / 12) == {"middle"}     # 2.0 lies in the step from 1.9566..


@pytest.mark.parametrize("spec, msg", [
    ({"down": [["pinky", 0.0, 1.0]]}, "unknown finger"),
    ({"down": [["index", 1.0, 1.0]]}, "must come after"),
    ({"down": [], "speed": 3}, "unknown key"),
    ({"down": [], "deg": {"index": [1, 2]}}, "[a, b, c]"),
])
def test_bad_tables_are_refused_with_the_reason(spec, msg):
    with pytest.raises(KP.PressError, match=msg.replace("[", r"\[")):
        KP.finger_keys("relaxed", spec)


def test_a_solved_thumb_is_refused():
    with pytest.raises(KP.PressError, match="solve"):
        KP.finger_keys("point", {"down": [["thumb", 0.0, 1.0]]})


def test_a_hand_changes_its_shape_only_outside_its_presses():
    spec = {"down": [["index", 1.0, 1.2], ["index", 3.0, 3.2]]}
    KP.check_keys("relaxed", spec, [{"t": 0.5, "fingers": "curled"}, {"t": 3.6, "fingers": "flat"}, {"t": 2.0}])
    with pytest.raises(KP.PressError, match="changes the fingers"):
        KP.check_keys("relaxed", spec, [{"t": 2.0, "fingers": "fist"}])


@pytest.mark.parametrize("curls", [(30, 38, 20), (5, 45, 30), (20, 30, 20)])
def test_a_pressed_fingertip_goes_straight_toward_the_palms_side_by_depth(curls):
    lengths = (0.042, 0.025, 0.02)
    d = KP.press_curls(curls, lengths, 0.008)
    x0, y0 = KP._tip(lengths, *curls)
    x1, y1 = KP._tip(lengths, *(c + v for c, v in zip(curls, d)))
    assert y1 - y0 == pytest.approx(0.008, abs=2e-4)
    assert abs(x1 - x0) < 5e-4                              # neither back toward the wrist nor away
    assert d[2] == pytest.approx(KP.COUPLE * d[1])


@pytest.mark.parametrize("curls", [(0, 0, 0), (14, 22, 14)])
def test_a_nearly_straight_finger_presses_as_near_straight_down_as_it_bends(curls):
    lengths = (0.042, 0.025, 0.02)
    x0, y0 = KP._tip(lengths, *curls)
    x1, y1 = KP._tip(lengths, *(c + v for c, v in zip(curls, KP.press_curls(curls, lengths, 0.008))))
    assert y1 - y0 > 0.9 * 0.008 and abs(x1 - x0) < 0.15 * 0.008


def test_depth_is_the_default_press_and_the_thumb_takes_its_own_curl():
    keys = KP.finger_keys("relaxed", {"down": [["middle", 1.0, 1.5], ["thumb", 1.0, 1.5]]},
                          lengths={f: (0.042, 0.025, 0.02) for f in FG.curls("relaxed")})
    down = next(s for t, s in keys if abs(t - 1.0) < 1e-9)
    assert down["thumb"] == pytest.approx([c + d for c, d in zip(FG.curls("relaxed")["thumb"], KP.DEG_THUMB)])
    assert down["middle"] != pytest.approx(list(FG.curls("relaxed")["middle"]))
