"""order_flips: the order a cut-out look laid its pieces in, as mkr keeps it beside the frames (mkr.keep_order)."""
import json

import pytest

from mkmmd.checks import Context
from mkmmd.checks import order as OR
from mkmmd.project import Project
from mkmmd.render import mkr as MKR

MATS = ["neck", "fretboard", "strings", "frets", "skin"]
GROUPS = [0, 1, 1, 2, 3, 4]                     # per material id (0: the background): the neck and its board one piece


def _project(tmp_path):
    (tmp_path / "mk.toml").write_text('[project]\nfps = 30\nframe0 = 1\nduration = 1\n\n[[output]]\nname = "o"\n'
                                      'size = [200, 100]\n', encoding="utf-8")
    return Project.load(tmp_path)


def _looks(frames_dir, frames, layer=""):
    """compose_jobs-like records, one job a frame (ids from the frame)."""
    return {f: {"id": f, "files": [str(frames_dir / layer / f"{f:05d}.png")], "table": [[None] * 6, GROUPS, [0.0] * 5],
                "materials": MATS} for f in frames}


def _line(f, frames_dir, pieces, layer="", shot="s"):
    """One OrderLog line: `pieces` [(group, median m, nearer m, pixels at 2x, box)] in any order, laid far to near as
    the cut-out lays them (by median less nearer, then by group)."""
    laid = sorted(pieces, key=lambda p: (-(p[1] - p[2]), p[0]))
    return json.dumps({"job": f, "frame": f, "shot": shot, "look": "paper",
                       "file": str(frames_dir / layer / f"{f:05d}.png"), "pieces": [list(p) for p in laid]})


def _render(frames_dir, frames, pieces_at, layer="", shot="s"):
    """What mk render keeps after mkr finished `frames`: pieces_at(f) the frame's pieces."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    fresh = frames_dir / ".order-test.jsonl"
    fresh.write_text("\n".join(_line(f, frames_dir, pieces_at(f), layer, shot) for f in frames) + "\n", encoding="utf-8")
    MKR.keep_order(frames_dir, fresh, _looks(frames_dir, frames, layer))


def _check(proj, args, frames=range(1, 31)):
    m = OR.OrderFlips()
    st = m.needs(args, Context(None, proj), None)
    return m.compute(args, Context(None, proj), None, list(frames), st)


NECK = (1, 2.000, 0.0, 40000, [10, 10, 90, 60])
SKIN = (4, 2.300, 0.0, 30000, [0, 0, 120, 99])
FAR = (3, 9.0, 0.0, 400, [150, 10, 190, 20])          # the frets off on their own, far behind: no box shared


def _strings(f):
    """The strings' median crosses the neck's on frames 11-15: laid before it there (buried), after it elsewhere."""
    return (2, 2.0005 if 11 <= f <= 15 else 1.9990, 0.0, 6000, [12, 20, 88, 40])


def test_two_pieces_whose_medians_cross_flip(tmp_path):
    proj = _project(tmp_path)
    d = tmp_path / "renders" / "final" / "o"
    _render(d, range(1, 31), lambda f: [NECK, SKIN, FAR, _strings(f)])
    value, detail = _check(proj, {})
    assert value == 1 and detail["by_shot"]["s"] == {"frames": 30, "flips": 1, "crossings": 0, "at_risk": 0}
    (flip,) = detail["flips"]
    assert {flip["a"], flip["b"]} == {"neck+fretboard", "strings"}
    # the strings under the neck on 11-15, over it on the rest; the gaps on each side in mm, two changes
    under = flip["a_under_b"] if flip["a"] == "strings" else flip["a_over_b"]
    assert under == "11-15" and flip["changes"] == 2 and flip["at_frame"] == 11
    assert sorted(abs(v) for v in flip["gap_mm"]["a_under_b"] + flip["gap_mm"]["a_over_b"]) == \
        pytest.approx([0.5, 0.5, 1.0, 1.0], abs=1e-3)
    assert "11-15" in detail["lines"][0]
    # by design: ignored by name; a nearer that keeps the strings 3 mm over the neck on every frame: no flip, no risk
    assert _check(proj, {"ignore": [["*strings*", "neck"]]})[0] == 0
    assert _check(proj, {"pairs": [["strings", "neck"]]})[0] == 1 and _check(proj, {"pairs": [["skin", "neck"]]})[0] == 0
    # the strings passing 2 cm behind the neck and back: a crossing, not a coin toss (toss_mm 5)
    _render(d, range(1, 31), lambda f: [NECK, SKIN, FAR, (2, 2.02 if 11 <= f <= 15 else 1.98, 0.0, 6000,
                                                          [12, 20, 88, 40])])
    value, detail = _check(proj, {})
    assert value == 0 and detail["by_shot"]["s"]["crossings"] == 1
    assert _check(proj, {"toss_mm": 25})[0] == 1
    _render(d, range(1, 31), lambda f: [NECK, SKIN, FAR, (2, _strings(f)[1], 0.003, 6000, [12, 20, 88, 40])])
    value, detail = _check(proj, {})
    assert value == 0 and detail["at_risk"] == []


def test_a_close_pair_that_never_flips_is_at_risk_and_small_pieces_are_left_out(tmp_path):
    proj = _project(tmp_path)
    d = tmp_path / "renders" / "final" / "o"
    _render(d, range(1, 11), lambda f: [NECK, SKIN, (2, 1.9990 - 0.0001 * f, 0.0, 6000, [12, 20, 88, 40])])
    value, detail = _check(proj, {"margin_mm": 1.45})
    assert value == 0 and detail["at_risk_pairs"] == 1
    risk = detail["at_risk"][0]
    assert risk["min_gap_mm"] == pytest.approx(1.1, abs=1e-3) and risk["frames"] == "1-4"
    # a strings piece of 1500 px at twice the size is 375 frame pixels: under min_px 400 it is not judged
    _render(d, range(1, 31), lambda f: [NECK, SKIN, (2, _strings(f)[1], 0.0, 1500, [12, 20, 88, 40])])
    assert _check(proj, {"min_px": 400})[0] == 0
    assert _check(proj, {"min_px": 300})[0] == 1


def test_kept_frames_keep_their_order_and_each_layer_is_judged_apart(tmp_path):
    proj = _project(tmp_path)
    d = tmp_path / "renders" / "final" / "o"
    _render(d, range(1, 31), lambda f: [NECK, SKIN, _strings(f)])
    # a later render redraws 21-30 (now steady) and keeps 1-20 with their order; a plate of another shot flips apart
    _render(d, range(21, 31), lambda f: [NECK, SKIN, _strings(1)])
    _render(d, range(1, 31), lambda f: [NECK, SKIN, _strings(f + 5)], layer="plate/p", shot="p")
    doc = MKR.load_order(d)
    assert len(doc["files"]) == 60 and set(doc["pieces"]) == {MKR.order_key(MATS, GROUPS)}
    value, detail = _check(proj, {})
    assert value == 2 and set(detail["by_shot"]) == {"s", "p (plate/p)"}
    assert _check(proj, {"shots": ["p"]})[0] == 1
    # a frame composed on the CPU (no line from mkr) loses its old order with its picture
    MKR.keep_order(d, d / ".none.jsonl", _looks(d, range(11, 16)))
    assert _check(proj, {"shots": ["s"]})[0] == 0
    with pytest.raises(OR.CheckError):
        _check(proj, {"shots": ["nowhere"]})
