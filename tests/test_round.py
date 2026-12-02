"""mk round (mkmmd/cli/round.py) and its diff (mkmmd/render/rounddiff.py, `mkr diff`): two tiny frames folders with a
shot table, no Blender. The tests that compare pixels need the mkr binary (MK_MKR or the release build)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from mkmmd.cli import main as CLI
from mkmmd.cli import round as RO
from mkmmd.render import mkr as MKR
from mkmmd.render import reuse as RU
from mkmmd.render import rounddiff as RD

SHOTS = [{"name": "open", "from": 1}, {"name": "verse", "from": 4}, {"name": "spare", "from": 1, "plate": True}]
FRAMES = range(1, 7)


def needs_mkr():
    try:
        exe = MKR.binary()
    except MKR.EngineError as e:
        pytest.skip(str(e))
    import subprocess
    if subprocess.run([str(exe), "diff", "--help"], capture_output=True).returncode != 0:
        pytest.skip(f"{exe} has no `diff` (build mkr)")


def png(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, np.uint8)).save(path)


def folder(d, keys, changes=()):
    """Frames 1..6 (8 x 8 grey), a plate layer `plate/far` on frames 2 and 5 and a point layer on frame 3, and their
    keys; `changes`: (relative path, (x, y)) pixels set to red."""
    base = np.full((8, 8, 3), 90, np.uint8)
    for f in FRAMES:
        png(d / f"{f:05d}.png", base)
    for f in (2, 5):
        png(d / "plate" / "far" / f"{f:05d}.png", base)
    (d / "point" / "p1").mkdir(parents=True, exist_ok=True)
    (d / "point" / "p1" / "00003.json").write_text('{"x": 1}')
    for rel, (x, y) in changes:
        img = base.copy()
        img[y, x] = [250, 0, 0]
        png(d / rel, img)
    RU.save(d, keys, {})
    return d


def pair(tmp_path):
    """A baseline and the frames now: frame 5 moved (shot verse), frame 2's plate moved (shot open), and their keys
    with them; every other frame keeps its key."""
    keys = {f: f"k{f}" for f in FRAMES}
    a = folder(tmp_path / "o.accepted", keys)
    b = folder(tmp_path / "o", {**keys, 2: "new2", 5: "new5"},
               [("00005.png", (6, 1)), ("plate/far/00002.png", (1, 6))])
    return a, b


def test_equal_keys_open_no_file(tmp_path):
    keys = {f: f"k{f}" for f in FRAMES}
    a, b = folder(tmp_path / "a", keys), folder(tmp_path / "b", keys, [("00004.png", (0, 0))])
    files = [p for d in (a, b) for p in d.rglob("*") if p.is_file() and p.name != "keys.json"]
    for p in files:                                 # a file opened would fail the diff
        p.chmod(0)
    try:
        p = RD.plan(a, b)
        assert (p["frames"], p["same_key"], p["compare"]) == (6, 6, [])
        d = RD.diff(a, b, SHOTS, tmp_path / "work")
        assert (d["by_shot"], d["decoded"], d["same_bytes"]) == ({}, 0, 0)
    finally:
        for p in files:
            p.chmod(0o644)
    # a frame without a key on one side is compared, all its files (the frame and its layers)
    RU.save(b, {f: f"k{f}" for f in FRAMES if f != 2}, {})
    assert RD.plan(a, b)["compare"] == ["00002.png", "plate/far/00002.png"]


def test_the_diff_says_by_shot_and_layer_what_moved(tmp_path):
    needs_mkr()
    a, b = pair(tmp_path)
    (b / "point" / "p1" / "00005.json").write_text('{"x": 2}')     # a layer's file that is new on frame 5
    d = RD.diff(a, b, SHOTS, tmp_path / "work", expect=["open"])
    assert d["compared"] == 5 and d["same_key"] == 4
    assert d["by_shot"] == {
        "open": {"plate/far": {"frames": 1, "runs": [[2, 2]], "pixels": 1, "pixels8": 1, "max": 160,
                               "box": [0.125, 0.75, 0.25, 0.875]}},
        "verse": {"frame": {"frames": 1, "runs": [[5, 5]], "pixels": 1, "pixels8": 1, "max": 160,
                            "box": [0.75, 0.125, 0.875, 0.25]},
                  "point": {"frames": 1, "runs": [[5, 5]], "pixels": 0, "pixels8": 0, "max": 0, "box": None,
                            "only_in": {"now": 1}}}}
    assert d["unexpected"] == ["verse"]
    assert RD.diff(a, b, SHOTS, tmp_path / "work")["unexpected"] == []      # nothing expected: it only reports


def project(tmp_path):
    """A project whose frames folder and baseline are `pair`'s, and whose bake has SHOTS."""
    (tmp_path / "mk.toml").write_text('[project]\nfps = 30\nframe0 = 1\nduration = 0.2\nblend = "build/s.blend"\n\n'
                                      '[[output]]\nname = "o"\nsize = [8, 8]\n')
    bake = tmp_path / "build" / "s.bake"
    bake.mkdir(parents=True)
    (bake / "bake.json").write_text(json.dumps({"shots": SHOTS}))
    pair(tmp_path / "renders" / "final")
    return tmp_path


def round_(proj, monkeypatch, capsys, *flags, checks=()):
    """`mk round` on `proj` with the build, the render, the checks (answering `checks`) and the post answered without
    Blender or the GPU."""
    calls = []

    def mk(argv):
        calls.append(argv[0])
        if argv[0] == "render":
            return 0, {"outputs": {"o": {"rendered": 0, "by_shot": ["open: kept 3, drawn 0", "verse: kept 3, drawn 0"]}}}, 0.1
        if argv[0] == "check":
            ok = all(r["ok"] for r in checks)
            return (0 if ok else 1), {"ok": ok, "passed": sum(r["ok"] for r in checks),
                                      "failed": sum(not r["ok"] for r in checks), "results": list(checks)}, 0.1
        return 0, {}, 0.1
    monkeypatch.setattr(RO, "_mk", mk)
    args = CLI.build_parser().parse_args(["round", "--project", str(proj), "--output", "o", *flags])
    code = args.func(args)
    return code, json.loads(capsys.readouterr().out), calls


def test_a_check_failing_at_the_baseline_is_known_until_it_gets_worse(tmp_path, monkeypatch, capsys):
    proj = project(tmp_path)
    with open(proj / "mk.toml", "a") as fh:
        for name in ("steady", "trade", "spare"):
            fh.write(f'\n[[check]]\nname = "{name}"\nmetric = "jitter"\nmax = 0.5\n')

    def res(steady, trade, spare):
        return [{"name": n, "metric": "jitter", "value": v, "max": 0.5, "ok": v <= 0.5}
                for n, v in (("steady", steady), ("trade", trade), ("spare", spare))]
    # no baseline yet: a failing check fails the round
    assert RO.judge_checks(res(0.1, 2.4, 0.1), None)["failing"][0]["why"] == "no baseline"
    code, acc, _ = round_(proj, monkeypatch, capsys, "--accept", checks=res(0.1, 2.4, 0.9))
    assert code == 0 and acc["checks"] == {"passed": 1, "failed": ["trade", "spare"]}
    go = lambda *flags, now: round_(proj, monkeypatch, capsys, "--no-build", "--no-post", *flags, checks=now)[:2]
    code, rep = go(now=res(0.1, 2.4, 0.7))                       # as bad as at the baseline, and better: known
    assert code == 0 and [k["name"] for k in rep["steps"]["checks"]["known"]] == ["trade", "spare"]
    md = (proj / "out" / "round" / os.path.basename(rep["packet"]) / "report.md").read_text()
    assert "## Known failing checks" in md and "- trade: baseline 2.4, now 2.4" in md
    code, rep = go(now=res(0.1, 2.5, 0.7))                       # worse than at the baseline
    assert code == 1 and rep["steps"]["checks"]["failing"] == [
        {"name": "trade", "now": 2.5, "baseline": 2.4, "why": "worse"}]
    code, rep = go(now=res(0.6, 2.4, 0.9))                       # passed at the baseline, fails now
    assert code == 1 and [(f["name"], f["why"]) for f in rep["steps"]["checks"]["failing"]] == [("steady", "newly failing")]
    code, rep = go("--strict", now=res(0.1, 2.4, 0.9))           # strict: every failing check fails
    assert code == 1 and [f["why"] for f in rep["steps"]["checks"]["failing"]] == ["strict", "strict"]

def test_an_unexpected_shot_fails_the_round(tmp_path, monkeypatch, capsys):
    needs_mkr()
    proj = project(tmp_path)
    code, rep, calls = round_(proj, monkeypatch, capsys, "--expect", "open")
    assert code == 1 and not rep["ok"] and rep["failed"] == "unexpected shots verse"
    assert rep["steps"]["diff"]["unexpected"] == ["verse"]
    assert calls == ["build", "render"] and not (proj / "out").exists()      # no post, no packet
    with pytest.raises(RO.UsageError):                                       # a shot the cut does not have
        round_(proj, monkeypatch, capsys, "--expect", "open,chorus")


def test_a_pass_posts_and_hands_over_the_frames_that_moved(tmp_path, monkeypatch, capsys):
    needs_mkr()
    proj = project(tmp_path)
    code, rep, calls = round_(proj, monkeypatch, capsys, "--expect", "open,verse")
    assert code == 0 and rep["ok"] and calls == ["build", "render", "post"]
    packet = proj / "out" / "round" / os.path.basename(rep["packet"])
    assert sorted(p.name for p in (packet / "sheets").iterdir()) == ["open__plate_far.png", "verse__frame.png"]
    md = (packet / "report.md").read_text()
    assert "- frame: 1 frames (5), 1 pixels" in md and "sheets/verse__frame.png" in md
    # accepted: the frames now are the baseline, and the next round finds nothing moved without opening a file
    code, acc, _ = round_(proj, monkeypatch, capsys, "--accept")
    assert code == 0 and acc["keys"] == 6 and (proj / "renders" / "final" / "o.accepted" / "mk.toml").is_file()
    code, rep, _ = round_(proj, monkeypatch, capsys, "--no-build", "--no-post")
    assert code == 0 and rep["steps"]["diff"]["same_key"] == 6 and rep["steps"]["diff"]["by_shot"] == {}
