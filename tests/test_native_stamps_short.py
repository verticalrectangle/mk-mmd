"""The native build's short paths' rule (mkmmd.native.shortpath, mkmmd.native.stamps.Build._short): a change to some
shots' cameras alone, or to a look alone, is made on the saved build; every condition under which Blender's short
paths build whole (mkmmd.core.buildstamp.camera_change, look_change) has the native build follow the stamp's rule
instead. Fake stages on a seeded project, as tests/test_native_stamps.py; no Blender."""
import json

import pytest

from mkmmd.blender.build import reads as RD
from mkmmd.native import build as NB
from mkmmd.native import stamps as ST

NB.blender_stubs()
STAGES = ["pose", "shots", "keys", "bake"]       # (no save: its keep needs a scene; the rule does not)


def _pose(data, root):
    data["pose"]["a"]["t"]


def _shots(data, root):
    with RD.derived("cut"):                     # the cut's plan (Ctx.cut_plan)
        [s.get("from") for s in data["shot"]]
    [(s["name"], s.get("lens"), s.get("style")) for s in data["shot"]]
    data.get("vector")


def _keys(data, root):
    for k in data.get("key") or ():
        k["value"]


def _bake(data, root):
    with RD.derived("cut"):                     # the native bake's points (mkmmd.native.bake._points)
        json.dumps(data)                         # (its cache key: every value)


RUN = {"pose": _pose, "shots": _shots, "keys": _keys, "bake": _bake}


def _job(root, data):
    return {"project": {"root": str(root), "data": data, "fps": 30, "frame0": 31},
            "args": {"stages": STAGES, "out": str(root / "build" / "x.blend"), "cache": str(root / ".mk" / "cache")},
            "config": {}}


def _build(root, data, camera=None, look=None):
    """One build of the fake stages, its record for the short paths (`camera`: what recamera.record answers, with
    the samples file made; `look`: the shots stage's materials): the stamp's Build."""
    job = _job(root, data)
    b = ST.Build(job)
    if b.unchanged or b.short:
        return b
    for st in b.to_run(STAGES):
        b.before(None, st)
        RUN[st](job["project"]["data"], str(root))
        b.after(None, st, {})
    samples = root / "samples.json"
    samples.write_text("{}")
    cam = dict({"samples": str(samples), "reach": None, "points": [], "mounts": [], "touched": [], "refused": []},
               **(camera or {}))
    b._short_part = {"camera": cam, "look": {"owned": {}} if look is None else look}
    b.finish({"stages": {s: {} for s in STAGES}})
    return b


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "KEEP_FLOOR", 1e9)
    monkeypatch.setattr(ST.tempfile, "gettempdir", lambda: str(tmp_path / "scratch"))
    return tmp_path


def _data(**shot):
    s = [dict({"name": "a", "from": 0.0, "to": 1.0, "lens": 50}, **shot), {"name": "b", "from": 1.0, "to": 2.0,
                                                                          "lens": 35}]
    return {"pose": {"a": {"t": 1.0}}, "shot": s, "vector": {"tones": {"skin": "#ffeedd"}}}


def test_a_lens_alone_takes_the_camera_path(project):
    _build(project, _data())
    b = _build(project, _data(lens=60))
    assert b.short[0] == "cameras" and b.short[1]["shots"] == ["a"]


def test_another_table_changed_too_builds_by_the_rule(project):
    _build(project, _data())
    d = _data(lens=60)
    d["pose"]["a"]["t"] = 2.0
    b = _build(project, d)
    assert b.short is None and b.stages[b.first] == "pose"


def test_a_shot_key_that_is_no_camera_key_builds_by_the_rule(project):
    _build(project, _data())
    b = _build(project, _data(plate=True))
    assert b.short is None and b.first is not None


def test_a_stage_after_shots_reading_the_shots_builds_by_the_rule(project, monkeypatch):
    monkeypatch.setitem(RUN, "keys", lambda data, root: data["shot"][0]["lens"])
    _build(project, _data())
    assert _build(project, _data(lens=60)).short is None


def test_a_cut_that_moves_builds_by_the_rule(project):
    _build(project, _data())
    d = _data()
    d["transition"] = [{"from": "a", "to": "b", "kind": "dissolve", "seconds": 0.5}]
    assert _build(project, d).short is None


def test_a_camera_reading_a_target_the_stage_never_read_builds_by_the_rule(project):
    _build(project, _data())
    assert _build(project, _data(look={"prop": "lamp"})).short is None


def test_a_camera_a_later_stage_touched_builds_by_the_rule(project):
    _build(project, _data(), camera={"touched": ["a@main"]})
    assert _build(project, _data(lens=60)).short is None


def test_something_reading_a_shot_camera_builds_by_the_rule(project):
    _build(project, _data(), camera={"refused": ["type placed per shot or over the picture"]})
    assert _build(project, _data(lens=60)).short is None


def test_a_file_a_stage_read_changed_builds_by_the_rule(project, monkeypatch):
    f = project / "motion.vmd"
    f.write_bytes(b"one")

    def pose(data, root):
        data["pose"]["a"]["t"]
        with open(f, "rb") as fh:
            fh.read()
    monkeypatch.setitem(RUN, "pose", pose)
    _build(project, _data())
    f.write_bytes(b"two")
    b = _build(project, _data(lens=60))
    assert b.short is None and b.stages[b.first] == "pose"


def test_a_tone_alone_takes_the_look_path(project):
    _build(project, _data())
    d = _data()
    d["vector"]["tones"]["skin"] = "#ffffff"
    b = _build(project, d)
    assert b.short[0] == "looks" and b.short[1]["tables"] == ["vector"]


def test_a_shot_look_key_takes_the_look_path(project):
    _build(project, _data())
    b = _build(project, _data(style="vector"))
    assert b.short[0] == "looks" and b.short[1]["tables"] == ["shot"]


def test_a_breathing_project_builds_its_look_change_by_the_rule(project):
    d = _data()
    d["look"] = {"breathe": True}
    _build(project, d)
    d = _data(style="vector")
    d["look"] = {"breathe": True}
    assert _build(project, d).short is None


def test_a_look_change_without_the_shots_stage_record_builds_by_the_rule(project):
    _build(project, _data(), look={})
    b = _build(project, _data(style="vector"))
    assert b.short is None


def test_no_short_path_without_the_record(project, monkeypatch):
    monkeypatch.setattr(ST.Build, "_record", lambda self, traces: None)
    _build(project, _data())
    assert _build(project, _data(lens=60)).short is None


def test_the_native_bakes_reads_through_the_cut_are_no_reads_of_the_shots(project):
    """The bake reads the tables only through `derived` (its points): the record says shots alone read them."""
    _build(project, _data())
    doc = ST._load(ST.path(str(project / ".mk" / "cache"), str(project / "build" / "x.blend")))
    assert doc["short"]["by"]["shot"] == ["shots"] and "cut" in doc["short"]["derived"]


def test_a_change_no_short_path_takes_restarts_from_the_last_keep_before_it(project):
    """The stamp's `base`: the last stage before the first changed one whose keep is still on disk."""
    b = _build(project, _data())
    keep = project / "keep_pose"
    keep.mkdir()
    doc = ST._load(b.dir)
    doc["keeps"] = {"pose": {"folder": str(keep), "cpu": 0.0, "bytes": 0},
                    "shots": {"folder": str(project / "gone"), "cpu": 0.0, "bytes": 0}}
    ST._dump(b.dir, doc)
    b2 = ST.Build(_job(project, dict(_data(), key=[{"value": 1.0}])), dry=True)
    assert b2.short is None and STAGES[b2.first] == "keys" and STAGES[b2.base] == "pose"
    keep.rmdir()
    assert ST.Build(_job(project, dict(_data(), key=[{"value": 1.0}])), dry=True).base is None
