"""The native build's stamp (mkmmd.native.stamps): a stage whose traced reads changed runs again with the stages after
it; an untouched one is restored; a file a stage opened that changed makes it run. Fake stages on a seeded project."""
import os

import pytest

from mkmmd.native import build as NB
from mkmmd.native import stamps as ST

NB.blender_stubs()
STAGES = ["sets", "pose", "perform", "shots"]


def _sets(data, root):
    with open(os.path.join(root, "motion.vmd"), "rb") as fh:
        fh.read()


def _pose(data, root):
    t = data["pose"]["a"]["t"]
    data.setdefault("perform", {}).setdefault("a", {})["sway"] = t * 2      # as [[move]] writes [perform.a]


def _perform(data, root):
    assert data["perform"]["a"]["sway"] == data["pose"]["a"]["t"] * 2


def _shots(data, root):
    [s["lens"] for s in data["shot"]]


RUN = {"sets": _sets, "pose": _pose, "perform": _perform, "shots": _shots}


def _job(root, data):
    return {"project": {"root": str(root), "data": data},
            "args": {"stages": STAGES, "out": str(root / "build" / "x.blend"), "cache": str(root / ".mk" / "cache")},
            "config": {}}


def _build(root, data):
    """One build of the fake stages: (the stamp's Build, the stages run)."""
    job = _job(root, data)
    b = ST.Build(job)
    if b.unchanged:
        return b, []
    ran = []
    try:
        for st in b.to_run(STAGES):
            b.before(None, st)
            RUN[st](job["project"]["data"], str(root))
            b.after(None, st, {})
            ran.append(st)
    except BaseException:
        b.close()
        raise
    b.finish({"stages": {s: {} for s in ran}})
    return b, ran


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "KEEP_FLOOR", 1e9)          # nothing kept: a changed stage runs from START
    monkeypatch.setattr(ST.tempfile, "gettempdir", lambda: str(tmp_path / "scratch"))   # (no input there)
    (tmp_path / "motion.vmd").write_bytes(bytes(range(64)))
    return tmp_path


def _data(lens=50, t=1.5, extra=None):
    return {"pose": {"a": {"t": t, "other": extra}}, "shot": [{"name": "s", "lens": lens}]}


def test_unchanged_restores_every_stage(project):
    _, ran = _build(project, _data())
    assert ran == STAGES
    b, ran = _build(project, _data())
    assert b.unchanged and ran == []


def test_untouched_key_restores(project):
    _build(project, _data())
    b, ran = _build(project, _data(extra=[1, 2]))
    assert b.unchanged and ran == []


def test_traced_read_changed_runs_it_and_after(project):
    _build(project, _data())
    b, ran = _build(project, _data(lens=35))
    assert b.stages[b.first] == "shots" and "shot.[0].lens" in b.why and ran == STAGES   # nothing kept: from START
    b, ran = _build(project, _data(lens=35, t=2.0))
    assert b.stages[b.first] == "pose" and "pose.a.t" in b.why
    b, ran = _build(project, _data(lens=35, t=2.0))
    assert b.unchanged


def test_opened_file_changed_runs(project):
    _build(project, _data())
    p = project / "motion.vmd"
    st = p.stat()
    p.write_bytes(bytes(range(1, 65)))                  # the same size and mtime: only the content differs
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
    b, ran = _build(project, _data())
    assert b.stages[b.first] == "sets" and str(p) in b.why and ran == STAGES


def test_kept_scene_carries_material_handover(tmp_path):
    """A material's hand-over a stage changed (Material.lit: not in the scene file) is in the keep: a build restored
    from it bakes the same materials (the strings' ring mix was lost: 30 bake entries missing)."""
    from mkmmd.native.scn_native import Scene
    sc = Scene.read(NB.START)
    sc.materials.new("strings").lit = {"settings": {}, "tree": {"nodes": [{"name": "ring_mix"}]}}
    ex = ST._scene_extras(sc)
    sc.save(str(tmp_path / "scene"))
    back = Scene.read(str(tmp_path / "scene"))
    ST._scene_restore(back, ex)
    assert back.materials["strings"].lit == {"settings": {}, "tree": {"nodes": [{"name": "ring_mix"}]}}


def test_stamps_follow_the_user_config_and_the_environment_over_it(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text("native_stamps = true\n")
    monkeypatch.setenv("MK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv(ST.SWITCH)
    assert ST.on() is True
    monkeypatch.setenv(ST.SWITCH, "0")                  # as `--verify-stamps` gives its whole build
    assert ST.on() is False
