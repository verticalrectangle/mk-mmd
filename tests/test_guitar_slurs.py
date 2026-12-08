"""Slurs and kept fingers on a picked line (mkmmd.core.fretting `notes` with `keep` and notes marked "pull" or "hammer";
mkmmd.core.strum.pick_notes; mkmmd.core.strings.slur_hits; the string_play check's finger action): a pull-off and a
hammer-on are the fretting hand's alone, the fingers stay down behind and lift clear as a player's, and a line without
the new keys comes out exactly as before. Pure maths on the library guitar's card."""
import numpy as np
import pytest

from mkmmd.blender.library.props import electric_guitar_layout as GL
from mkmmd.checks import play as PL
from mkmmd.core import fretting as FR
from mkmmd.core import strings as CS
from mkmmd.core import strum as SM

TUNING = [40, 45, 50, 55, 59, 64]
LINE = [[19.5587, 65], [19.7087, 64], [19.9753, 62], [20.3253, 60], [20.692, 58], [21.292, 65], [21.492, 58],
        [21.6753, 65], [21.842, 58], [22.0087, 57], [22.2253, 58], [22.3753, 57], [22.592, 58], [22.7087, 60],
        [23.0753, 58], [23.5587, 57], [24.0253, 41]]
SLURRED = {1: "pull", 9: "pull", 10: "hammer", 11: "pull"}    # the open e off e1; G2 off G3, G3 onto G2, G2 off G3
TL = {"beats": [i * 0.5 for i in range(80)], "downbeats": [i * 2.0 for i in range(20)]}


@pytest.fixture(scope="module")
def guitar():
    neck, strum = GL.card("guitar")["use"]["grip"]
    return neck, strum


def spec(keep=False, marks=None):
    times = [list(n) + ([marks[i]] if marks and i in marks else []) for i, n in enumerate(LINE)]
    return dict({"tuning": TUNING, "position": 1, "times": times}, **({"keep": True} if keep else {}))


def in_force(states, t):
    """The shape a hand is in (or moving to) at t: the last whose move has begun."""
    return max((s for s in states if s[0] is None or s[0] - s[3] <= t + 1e-9), key=lambda s: -1e9 if s[0] is None else s[0])


def held_before(states, t):
    """The shape held just before the shape in force at t starts moving."""
    cur = in_force(states, t)
    return in_force(states, cur[0] - cur[3] - 1e-4)


def test_a_line_without_the_new_keys_comes_out_as_before(guitar):
    neck, strum = guitar
    placed, keys = FR.line(spec(), neck)
    assert [(n["string"], n["fret"], n["finger"]) for n in placed] == [
        (1, 1, "index"), (1, 0, None), (2, 3, "ring"), (2, 1, "index"), (3, 3, "ring"), (1, 1, "index"), (3, 3, "ring"),
        (1, 1, "index"), (3, 3, "ring"), (3, 2, "middle"), (3, 3, "ring"), (3, 2, "middle"), (3, 3, "ring"),
        (2, 1, "index"), (3, 3, "ring"), (3, 2, "middle"), (6, 1, "index")]
    assert all("slur" not in n for n in placed)
    assert [(k["t"], k["chord"], k["move"]) for k in keys] == [
        (19.5587, {"index": [1, 0]}, 0.12), (19.7087, {"index": [1, 0, "hover"]}, 0.1125), (19.9753, {"ring": [2, 2]}, 0.12),
        (20.3253, {"index": [2, 0]}, 0.12), (20.692, {"ring": [3, 2]}, 0.12), (21.292, {"index": [1, 0]}, 0.12),
        (21.492, {"ring": [3, 2]}, 0.12), (21.6753, {"index": [1, 0]}, 0.12), (21.842, {"ring": [3, 2]}, 0.12),
        (22.0087, {"middle": [3, 1]}, 0.12), (22.2253, {"ring": [3, 2]}, 0.12), (22.3753, {"middle": [3, 1]}, 0.1125),
        (22.592, {"ring": [3, 2]}, 0.12), (22.7087, {"index": [2, 0]}, 0.0875), (23.0753, {"ring": [3, 2]}, 0.12),
        (23.5587, {"middle": [3, 1]}, 0.12), (24.0253, {"index": [6, 0]}, 0.12)]
    assert all(k["fret"] == 1 for k in keys)
    picked = SM.pick_notes(placed, neck, strum)
    assert [(t, s) for t, _c, _w, s in picked] == [(t, n["string"]) for (t, _m), n in zip(LINE, placed)]
    strokes = SM.plan(SM.resolved({"rhythm": "notes"}), TL, notes=picked)
    assert len(strokes) == len(LINE)


def test_a_pull_off_is_the_fingers_own(guitar):
    neck, strum = guitar
    placed, _keys = FR.line(spec(True, SLURRED), neck)
    states, _ = FR.hand_states({"notes": spec(True, SLURRED)}, neck)
    assert [n.get("slur") for n in placed] == [SLURRED.get(i) for i in range(len(LINE))]
    picked = SM.pick_notes(placed, neck, strum)                       # no pick stroke for it
    assert [t for t, *_ in picked] == [t for i, (t, _m) in enumerate(LINE) if i not in SLURRED]
    for i, lower in ((1, None), (9, ("middle", 2))):                  # off e1 to the open e; off G3 to G2
        t, n, before = LINE[i][0], placed[i], placed[i - 1]
        flick = in_force(states, t)
        assert flick[0] == pytest.approx(t) and flick[3] <= FR.FLICK_LEAD + 1e-9   # the finger leaves its string ON the note
        assert flick[2][before["finger"]] == [before["string"], before["fret"] - 1, FR.FLICK_MARK]
        pressed = held_before(states, t)                              # ... from pressing its fret just before
        assert pressed[2][before["finger"]][:2] == [before["string"], before["fret"] - 1]
        assert before["finger"] not in FR.hovering(pressed[2])
        if lower:                                                     # the lower finger already down, from the note before
            assert FR.shape(pressed[2])[lower[0]] == (n["string"], lower[1] - 1) and lower[0] not in FR.hovering(pressed[2])
            assert in_force(states, before["t"] + 0.01)[2][lower[0]] == [n["string"], lower[1] - 1, FR.KEEP_MARK]
        tg = {x["finger"]: x for x in FR.finger_targets(neck, flick[2], 1)}[before["finger"]]
        on = np.asarray(FR.string_point(neck, before["string"], float(np.asarray(tg["point"]) @ FR._entry_frame(neck)[0])))
        side = float((np.asarray(tg["point"]) - on) @ FR._entry_frame(neck)[1])
        assert tg["hover"] and side == pytest.approx(FR.FLICK_ACROSS, abs=5e-4)        # beside it, toward the floor side
    pressed = CS.presses(states, 6)
    hits = sorted(CS.hits(SM.plan(SM.resolved({"rhythm": "notes"}), TL, notes=picked), {}, 0.02, SM.params({"rhythm": "notes"}))
                  + CS.slur_hits(placed))
    rings = CS.rings(pressed, hits, mono=True)
    for i, fret in ((1, 0), (9, 2)):                                  # it rings on from the new pitch ON its time, softer
        r = next(r for r in rings if r[0] == pytest.approx(LINE[i][0]))
        assert (r[2], r[3], r[4]) == (placed[i]["string"], fret, CS.SLUR_GAIN) and CS.SLUR_GAIN < 1.0


def test_a_hammer_on_falls_from_above_on_its_note(guitar):
    neck, strum = guitar
    placed, _keys = FR.line(spec(True, SLURRED), neck)
    states, _ = FR.hand_states({"notes": spec(True, SLURRED)}, neck)
    t, n = LINE[10][0], placed[10]
    assert (n["string"], n["fret"], n["finger"], n["slur"]) == (3, 3, "ring", "hammer")
    land = in_force(states, t)
    assert land[0] == pytest.approx(t) and land[3] <= FR.FALL + 1e-9                  # down fast, ON the note
    assert land[2]["ring"] == [3, 2] and land[2]["middle"] == [3, 1, FR.KEEP_MARK]     # the lower finger stays down
    up = held_before(states, t)
    assert up[2]["ring"] == [3, 2, FR.LIFT_MARK] and up[2]["middle"] == [3, 1]          # from well above it
    tg = {x["finger"]: x for x in FR.finger_targets(neck, up[2], 1)}["ring"]
    s_tg = float(np.asarray(tg["point"]) @ FR._entry_frame(neck)[0])
    over = float((np.asarray(tg["point"]) - FR.string_point(neck, 3, s_tg)) @ FR._entry_frame(neck)[2])
    assert over == pytest.approx(FR.LIFT_H + tg["radius"], abs=1e-6)
    assert t not in [p[0] for p in SM.pick_notes(placed, neck, strum)]
    rings = CS.rings(CS.presses(states, 6), sorted(CS.slur_hits(placed)), mono=True)
    assert next(r for r in rings if r[0] == pytest.approx(t))[2:4] == (3, 3)           # rings on from the higher fret


def test_fingers_are_kept_lifted_clear_and_down_just_ahead(guitar):
    neck, _strum = guitar
    states, placed = FR.hand_states({"notes": spec(True, SLURRED)}, neck)
    for n in placed:
        if not n["finger"] or n.get("slur"):
            continue
        land = in_force(states, n["t"])
        assert FR.shape(land[2])[n["finger"]] == (n["string"], n["fret"] - 1) and n["finger"] not in FR.hovering(land[2])
        before = held_before(states, n["t"])[2]
        if FR.marks(before).get(n["finger"]) == FR.LIFT_MARK:            # it came down just ahead of its note
            assert land[0] == pytest.approx(n["t"]) and 0.03 < land[3] <= FR.DOWN + 1e-9
        else:                                                            # or was down already: kept, or put down early
            assert FR.shape(before)[n["finger"]] == (n["string"], n["fret"] - 1)
    t = LINE[13][0]                                                   # C4 on B1 after G3: the G string's fingers lift
    after = in_force(states, t + FR.LET_GO + 1e-3)[2]
    assert after["ring"][2] == after["middle"][2] == FR.LIFT_MARK and after["index"] == [2, 0]
    assert in_force(states, t + 1e-3)[2]["ring"] == [3, 2]            # ... after the note (the hand does not jump for it)
    assert {s[1] for s in states} == {1}
    assert "little" not in in_force(states, 22.0)[2]                  # never used: the solver's own hover
    keys = FR.line(spec(True), neck)[1]                               # keep without slurs: every note picked, fingers kept
    assert all(FR.FLICK_MARK not in FR.marks(k["chord"]).values() for k in keys)


def test_slurs_are_checked(guitar):
    neck, _strum = guitar
    with pytest.raises(FR.FrettingError, match="keep = true"):
        FR.line(spec(False, {1: "pull"}), neck)
    with pytest.raises(FR.FrettingError, match="first note"):
        FR.line(spec(True, {0: "pull"}), neck)
    with pytest.raises(FR.FrettingError, match="hammer-on up"):
        FR.line(spec(True, {1: "hammer"}), neck)                       # E4 after F4 goes down
    with pytest.raises(FR.FrettingError, match="no string plays it"):
        FR.line(spec(True, {6: "pull"}), neck)                         # Bb3 off F4: seven frets on one string
    with pytest.raises(FR.FrettingError, match="third element"):
        FR.notes_of({"times": [[1.0, 60, "slide"]]})


def test_picked_strokes_alternate_over_the_picked_notes_only(guitar):
    neck, strum = guitar
    placed, _ = FR.line(spec(True, SLURRED), neck)
    strokes = SM.plan(SM.resolved({"rhythm": "notes", "follow": 0.03, "retreat": 0.04}), TL,
                      notes=SM.pick_notes(placed, neck, strum))
    t = [s.t for s in strokes]
    assert len(strokes) == len(LINE) - len(SLURRED) and all(LINE[i][0] not in t for i in SLURRED)
    assert [s.dir for s in strokes[:3]] == [1, -1, 1]                  # F4 down, D4 up (E4 pulled off between), C4 down


def test_the_check_sees_the_fingers_action_and_fails_a_missed_one(guitar):
    neck, _strum = guitar
    ts = np.arange(0.0, 0.5, 1.0 / 60.0)
    t = 0.25 - 0.008                                                  # the note 8 ms before a frame
    along, across, normal = FR._entry_frame(neck)
    s_at = float(np.asarray(neck["frets"][3]) @ along) + 0.01
    on = FR.string_point(neck, 3, s_at)
    pad = np.array([[x, 0.0, z] for x in (-0.004, 0.0, 0.004) for z in (0.0, 0.002, 0.004)])   # a fingertip's skin
    def track(offsets):                                               # (F, nv, 3): the pad at each frame's offset
        return np.array([on + o + pad[:, 0:1] * across + pad[:, 2:3] * normal for o in offsets])
    pull = [np.zeros(3) if f < t else FR.FLICK_ACROSS * across + 0.0025 * normal for f in ts]
    cross, _ = PL._slur_action("pull", ts, t, track(pull), neck, 3)
    assert cross is not None and abs(cross - t) <= PL.TIME_MS * 1e-3
    still = [np.zeros(3) for _ in ts]                                 # a finger that never leaves: missed
    assert PL._slur_action("pull", ts, t, track(still), neck, 3)[0] is None
    fall = [0.010 * normal if f < t else np.zeros(3) for f in ts]
    cross, fell = PL._slur_action("hammer", ts, t, track(fall), neck, 3)
    assert cross is not None and abs(cross - t) <= PL.TIME_MS * 1e-3 and fell >= PL.FALL_MM * 1e-3
    low = [0.0045 * normal if f < t else np.zeros(3) for f in ts]     # it barely lifted: not from above
    assert PL._slur_action("hammer", ts, t, track(low), neck, 3)[1] < PL.FALL_MM * 1e-3


def test_a_note_pinned_to_a_string_and_finger_is_played_there(guitar):
    neck, _strum = guitar
    times = [[1.0, 71], [2.0, 66], [3.0, 66, 3], [4.0, 60, 3], [5.0, 57, "pull", 3]]
    placed, _ = FR.line({"tuning": TUNING, "position": 1, "keep": True, "times": [[0.5, 65]] + times}, neck)
    assert [(n["string"], n["fret"]) for n in placed][3:5] == [(3, 11), (3, 5)]          # an octave shape's lower note
    assert (placed[5]["string"], placed[5]["fret"], placed[5]["slur"]) == (3, 2, "pull")     # a pin beside a slur mark
    assert FR.strings_of({"times": times}, FR.notes_of({"times": times})) == [None, None, 3, 3, 3]
    octaves = [[1.0, 66, 3, "index"], [2.0, 60, "index", 3], [3.0, 67, 3, "index"]]
    placed, _ = FR.line({"tuning": TUNING, "times": octaves}, neck)
    assert [(n["string"], n["fret"], n["position"], n["finger"]) for n in placed] == [
        (3, 11, 11, "index"), (3, 5, 5, "index"), (3, 12, 12, "index")]                 # the hand where an octave shape is
    with pytest.raises(FR.FrettingError, match="pinned to string 6"):
        FR.line({"tuning": TUNING, "times": [[1.0, 71, 6]]}, neck)                     # B4 is past the low E's last fret
    with pytest.raises(FR.FrettingError, match="little finger"):
        FR.line({"tuning": TUNING, "position": 3, "times": [[1.0, 60, 3, "little"]]}, neck)   # G5 by the little: from 2
    with pytest.raises(FR.FrettingError, match="third element"):
        FR.notes_of({"times": [[1.0, 60, 3, 2]]})                                       # two strings for one note


OCTAVES = [[1.0, 71, 1], [1.5, 66, 2], [2.0, 66, 3, "index"], [2.0, 78], [3.0, 60, 3, "index"], [3.0, 72], [4.0, 69, 2]]


def test_notes_sounded_together_are_one_shape_and_one_stroke(guitar):
    neck, strum = guitar
    placed, keys = FR.line({"tuning": TUNING, "times": OCTAVES}, neck)
    assert [(n["string"], n["fret"], n["position"], n["finger"], n.get("group")) for n in placed] == [
        (1, 7, 7, "index", None), (2, 7, 7, "index", None), (3, 11, 11, "index", 2), (1, 14, 11, "little", 2),
        (3, 5, 5, "index", 3), (1, 8, 5, "little", 3), (2, 10, 7, "little", None)]      # octave shapes: G and e
    assert [(k["t"], k["fret"], k["chord"]) for k in keys][2:4] == [
        (2.0, 11, {"index": [3, 0], "little": [1, 3]}), (3.0, 5, {"index": [3, 0], "little": [1, 3]})]
    states, _ = FR.hand_states({"notes": {"tuning": TUNING, "times": OCTAVES, "keep": True}}, neck)
    for t, fret in ((2.0, 11), (3.0, 5)):                             # kept: both down ON it, as one shape, and held
        land = in_force(states, t)
        assert (land[0], land[1], land[2]) == (pytest.approx(t), fret, {"index": [3, 0], "little": [1, 3]})
        assert set(FR.hovering(held_before(states, t)[2])) >= set(held_before(states, t)[2])     # from off the strings
        assert in_force(states, t + 0.5)[2] == land[2]
    picked = SM.pick_notes(placed, neck, strum)
    assert [p[0] for p in picked] == [1.0, 1.5, 2.0, 3.0, 4.0] and picked[2][3:] == (3, (3, 1))
    sp = SM.resolved({"rhythm": "notes"})
    strokes = SM.plan(sp, TL, notes=picked)
    assert [(s.dir, s.strings) for s in strokes] == [(1, None), (-1, None), (1, (3, 1)), (1, (3, 1)), (1, None)]
    a, c = (np.asarray(strum[k], float) / np.linalg.norm(strum[k]) for k in ("along", "across"))
    centre = np.asarray(strum["center"], float)
    cs = {s: float((FR.string_point(neck, s, float(centre @ a)) - centre) @ c) for s in range(1, 7)}
    hits = CS.hits(strokes, cs, 0.02, SM.params(sp))
    for t in (2.0, 3.0):                                              # the pick through G, the muted B, then e
        mine = [h for h in hits if t <= h[0] < t + 0.1]
        assert [h[1] for h in mine] == [3, 1] and 0.0 < mine[1][0] - mine[0][0] <= SM.PICK["attack"]
    rings = CS.rings(CS.presses(states, 6), hits, mono=True, chords=CS.chord_spans(strokes, SM.params(sp)))
    for t, end in ((2.0, 2.5), (3.0, 3.5)):                           # both ring on together, no other string
        mine = [r for r in rings if t <= r[0] < t + 0.1]
        assert sorted((r[2], r[3]) for r in mine) == sorted((n["string"], n["fret"]) for n in placed if n["t"] == t)
        assert all(r[1] > end for r in mine)
    alone = CS.rings(CS.presses(states, 6), hits, mono=True)          # without the spans the e would stop the G
    assert next(r for r in alone if r[2] == 3 and 2.0 <= r[0] < 2.1)[1] < 2.02
    with pytest.raises(FR.FrettingError, match="sounded together"):
        FR.line({"tuning": TUNING, "times": [[1.0, 60, 3], [1.0, 64, 3]]}, neck)       # one string for both
    with pytest.raises(FR.FrettingError, match="sounded together are picked"):
        FR.line({"tuning": TUNING, "keep": True, "times": [[1.0, 60], [2.0, 62, "hammer"], [2.0, 74]]}, neck)


def test_a_lead_between_keyed_chords(guitar):
    neck, strum = guitar
    notes = {"tuning": TUNING, "times": [[2.0, 66, 3, "index"], [2.0, 78], [2.5, 71, 1], [4.0, 71, 1]]}
    h = {"keys": [{"t": 0.0, "fret": 1, "chord": "G"}, {"t": 3.5, "fret": 1, "chord": "C"}], "notes": notes}
    states, placed = FR.hand_states(h, neck)
    assert [s[:3] for s in states] == [(None, 1, "G"), (2.0, 11, {"index": [3, 0], "little": [1, 3]}),
                                       (2.5, 7, {"index": [1, 0]}), (3.5, 1, "C"), (4.0, 7, {"index": [1, 0]})]
    assert len(placed) == 4 and all(s[3] == FR.MOVE for s in states[1:])
    with pytest.raises(FR.FrettingError, match="leave out keep"):
        FR.hand_states(dict(h, notes=dict(notes, keep=True)), neck)
    assert FR.hand_states({"keys": h["keys"]}, neck) == ([(None, 1, "G", 0.0), (3.5, 1, "C", FR.MOVE)], None)
    rhythm = SM.resolved({"rhythm": "beats:8", "from": 0.0, "to": 1.6})       # the chords strummed, the lead picked
    lead = SM.resolved({"rhythm": "notes", "from": 1.9, "to": 3.0})
    picked = SM.pick_notes(placed, neck, strum)
    strums = SM.plan(rhythm, TL, notes=picked, hand=rhythm)
    picks = SM.plan(lead, TL, notes=picked, hand=rhythm)
    assert all(s.own is None for s in strums) and all(s.own == SM.params(lead) for s in picks)
    assert [(s.t, s.strings) for s in picks] == [(2.0, (3, 1)), (2.5, None)]
    strokes = sorted(strums + picks, key=lambda s: s.t)
    u = SM.path(strokes, np.arange(0.0, 3.2, 0.002), 0.025, **SM.params(rhythm))["u"]
    for s in picks:                                                   # a pick's small stroke, not the strum's sweep
        assert s.attack == SM.PICK["attack"]
        near = u[np.abs(np.arange(0.0, 3.2, 0.002) - s.t) <= 0.04]
        assert near.max() - near.min() < SM.DEFAULTS["span"]
    assert SM.plan(lead, TL, notes=picked)[0].own is None             # a hand that only picks: as before


def test_an_arpeggio_is_picked_from_the_held_chord_and_rings_on(guitar):
    neck, _strum = guitar
    down = [p - 1 for p in TUNING]                                    # tuned a half step down: the shapes are the same
    times = [[0.0, 47, 5], [0.25, 51, 4], [0.5, 54, 3], [0.75, 59, 2],                    # C shape: B2 D#3 F#3 B3
             [2.0, 42, 6], [2.25, 46, 5], [2.5, 58, 2], [3.0, 68, 1]]                     # G shape, then off it: a line
    h = {"keys": [{"t": 0.0, "fret": 1, "chord": "C"}, {"t": 2.0, "chord": "G"}], "notes": {"tuning": down, "times": times}}
    states, placed = FR.hand_states(h, neck)
    assert [s[:3] for s in states[:3]] == [(None, 1, "C"), (2.0, 1, "G"), (2.0, 1, {"ring": [6, 2]})]   # the C run: no key
    assert [n.get("held") for n in placed] == [0, 0, 0, 0, None, None, None, None]   # one note off the chord: a line
    assert [(n["string"], n["fret"]) for n in placed[:4]] == [(5, 3), (4, 2), (3, 0), (2, 1)]
    spans = CS.held_spans(placed)
    assert spans == [(pytest.approx(0.0, abs=1e-3), pytest.approx(0.78))]
    pressed = CS.presses(states, 6)
    hits = [(n["t"] + 0.006, n["string"], 1.0) for n in placed]
    rung = CS.rings(pressed, hits, mono=True, chords=spans)
    b2 = next(r for r in rung if r[2] == 5 and r[0] < 0.1)
    assert b2[3] == 3 and 1.8 < b2[1] <= 2.0                         # rings under the held chord until the change
    alone = CS.rings(pressed, hits, mono=True)
    assert next(r for r in alone if r[2] == 5 and r[0] < 0.1)[1] < 0.3   # a line: the next note mutes it


def test_an_unpinned_line_on_chord_tones_keeps_its_keys(guitar):
    neck, _strum = guitar
    down = [p - 1 for p in TUNING]
    times = [[0.0, 47], [0.25, 51]]                  # placed on the C shape's A 3rd and D 2nd frets, no string pinned
    h = {"keys": [{"t": 0.0, "fret": 1, "chord": "C"}], "notes": {"tuning": down, "times": times}}
    states, placed = FR.hand_states(h, neck)
    assert all(FR.plays("C", 1, n) for n in placed)                  # it lands on the held chord ...
    assert all("held" not in n for n in placed) and CS.held_spans(placed) == []    # ... and is still a line
    line = [(k["t"], k["fret"], k["chord"], k["move"]) for k in FR.hand_keys(FR.line(h["notes"], neck)[0], FR.MOVE)]
    assert states == [(None, 1, "C", 0.0)] + sorted(line, key=lambda s: s[0])     # a line's keys, as before
