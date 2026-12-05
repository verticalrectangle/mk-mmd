"""The stamp a native short path leaves (mkmmd.native.shortpath, mkmmd.native.stamps.Build.short_finish): it watches
what the stamp of a whole build of the same mk.toml watches, each read as the path left it, so a build with nothing
changed after a path is unchanged and an edit after a path takes its own short path; a file a kept stage read from
outside the build still makes that stage run; a build that takes no short path says why. Fake stages on a seeded
project, driven as shortpath.run drives the stamp (the camera path's bake rows and the look path's clip keys made in
place of the kept bake: `stamps.behalf`); no Blender."""
import copy
import json
import os
import subprocess
import sys

import pytest

from mkmmd.blender.build import reads as RD
from mkmmd.native import build as NB
from mkmmd.native import stamps as ST

NB.blender_stubs()
STAGES = ["pose", "shots", "clip", "save", "bake"]


def _pose(data, root):
    data["pose"]["a"]["t"]
    with open(os.path.join(root, "motion.vmd"), "rb") as fh:     # read from outside the build
        fh.read()


SCENE = {}                                       # the native scene the stages hand on: the cameras' lenses


def _shots(data, root):
    with RD.derived("cut"):
        [s.get("from") for s in data["shot"]]
    cams = [(s["name"], s.get("lens"), s.get("style")) for s in data["shot"]]
    SCENE["lens"] = [c[1] for c in cams]
    data.get("vector")


def _clip(data, root):
    pass                                         # natively the search is the bake's


def _save(data, root):
    os.makedirs(os.path.join(root, "build", "x.scene"), exist_ok=True)
    with open(os.path.join(root, "build", "x.scene", "scene.json"), "w") as fh:
        fh.write(json.dumps(SCENE))


def _bake(data, root):
    with RD.derived("cut"):
        json.dumps(data)
    with open(os.path.join(root, "part.bin"), "rb") as fh:       # read from outside the build (a part's file)
        fh.read()
    clip = os.path.join(root, "build", "clip.json")              # written by the bake's own program (`mkr-rig`)
    scene = os.path.join(root, "build", "x.scene", "scene.json")
    subprocess.run([sys.executable, "-c", "import json, sys; "
                    "open(sys.argv[2], 'w').write(json.dumps({'keys': json.load(open(sys.argv[1]))['lens']}) + '\\n')",
                    scene, clip], check=True)
    with open(clip, encoding="utf-8") as fh:                     # read back (the keys put on the cameras)
        json.load(fh)


RUN = {"pose": _pose, "shots": _shots, "clip": _clip, "save": _save, "bake": _bake}


def _camera_rows(root):
    """The camera path's bake (camerabake): the search of the cameras merged into clip.json from Python."""
    clip = os.path.join(root, "build", "clip.json")
    with open(clip, encoding="utf-8") as fh:
        json.load(fh)
    with open(os.path.join(root, "build", "x.scene", "scene.json"), encoding="utf-8") as fh:
        lens = json.load(fh)["lens"]
    with open(clip, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"keys": lens}) + "\n")


def _clip_keys(root):
    """The look path's clip keys put on the saved scene, saved again (shortpath._clip_keys)."""
    with open(os.path.join(root, "build", "clip.json"), encoding="utf-8") as fh:
        json.load(fh)
    _save(None, root)


def _job(root, data):
    return {"project": {"root": str(root), "data": data, "fps": 30, "frame0": 31},
            "args": {"stages": STAGES, "out": str(root / "build" / "x.blend"), "cache": str(root / ".mk" / "cache")},
            "config": {}}


def _note(b, root):
    samples = root / "samples.json"
    samples.write_text("{}")
    b._short_part = {"camera": {"samples": str(samples), "reach": None, "points": [], "mounts": [], "touched": [],
                                "refused": []}, "look": {"owned": {}}}


def _build(root, data, force=False):
    """One build as mkmmd.native.build runs it with the stamp: (the stamp's Build, what it did: "unchanged", "rule",
    "cameras" or "looks", the report)."""
    job = _job(root, data)
    b = ST.Build(job, force=force)
    if b.unchanged:
        return b, "unchanged", b.result()
    if not b.short:
        view = job["project"]["data"]
        for st in b.to_run(STAGES):
            b.before(None, st)
            RUN[st](view, str(root))
            b.after(None, st, {})
        _note(b, root)
        return b, "rule", b.finish({"stages": {s: {} for s in STAGES}})
    kind, got = b.short
    assert b.restore_saved()
    with open(os.path.join(b.old["keeps"]["save"]["folder"], "scene.json")) as fh:
        SCENE.update(json.load(fh))              # the kept scene (`Build.scene`)
    if kind == "cameras":                        # the cameras made again (shots.replay)
        SCENE["lens"] = [s.get("lens") for s in b.data0["shot"]]
    view = ST.wrap(b.data0)
    job["project"]["data"] = view
    after, kept = (["clip", "save"], ["bake"]) if kind == "cameras" else (["save"], ["clip", "bake"])
    b.resume(b.stages.index(after[0]), kind, kept)
    for st in after:
        b.before(None, st)
        RUN[st](view, str(root))
        b.after(None, st, {})
    with ST.behalf():                            # in place of the bake kept
        if kind == "cameras":
            _camera_rows(str(root))
        else:
            _clip_keys(str(root))
    _note(b, root)
    res = b.short_finish({"stages": {s: {} for s in after}}, ("shot",) if kind == "cameras" else tuple(got["tables"]))
    return b, kind, res


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "KEEP_FLOOR", 1e9)

    def keep(self, ctx, st):                     # the save's keep: the scene, natively a scene file
        if st != "save":
            return None
        folder = os.path.join(self.dir, "keep", "save")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "scene.json"), "w") as fh:
            fh.write(json.dumps(SCENE))
        return {"folder": folder, "bytes": 0}
    monkeypatch.setattr(ST.Build, "_keep", keep)
    roots = []
    for name in ("p", "whole"):                  # the project, and a twin a whole build of the same tables goes to
        root = tmp_path / name
        monkeypatch.setattr(ST.tempfile, "gettempdir", lambda: str(tmp_path / "scratch"))
        (root / "build").mkdir(parents=True)
        (root / "motion.vmd").write_bytes(b"motion")
        (root / "part.bin").write_bytes(b"part")
        roots.append(root)
    return roots


def _data(lens=50, skin="#ffeedd"):
    return {"pose": {"a": {"t": 1.0}}, "vector": {"tones": {"skin": skin}},
            "shot": [{"name": "a", "from": 0.0, "to": 1.0, "lens": lens}, {"name": "b", "from": 1.0, "to": 2.0,
                                                                             "lens": 35}]}


def _watched(root):
    """Per stage: the files (under the project as `<P>`), tables and folders the stamp of `root` watches."""
    doc = ST._load(ST.path(str(root / ".mk" / "cache"), str(root / "build" / "x.blend")))
    put = lambda p: p.replace(str(root), "<P>")
    return {s: ({put(p) for p in t.stamps}, dict(t.tables), dict(t.dtables), {put(d) for d in t.listings})
            for s, t in doc["traces"].items() if s != ST.SETUP}


def _as_whole(roots, data):
    """The stamp of `roots[0]` watches what a whole build's stamp of the same tables watches, every read as it is."""
    _build(roots[1], copy.deepcopy(data), force=True)
    assert _watched(roots[0]) == _watched(roots[1])


@pytest.mark.parametrize("edits", [
    [("cameras", 60), ("looks", "#ffffff")],
    [("looks", "#ffffff"), ("cameras", 60)],
    [("cameras", 60), ("cameras", 70)],
    [("looks", "#ffffff"), ("looks", "#000000")],
], ids=["camera-look", "look-camera", "camera-camera", "look-look"])
def test_each_edit_after_a_short_path_takes_its_own_and_nothing_changed_after_it_is_unchanged(project, edits):
    root = project[0]
    data = _data()
    assert _build(root, copy.deepcopy(data))[1] == "rule"
    for kind, value in edits:
        if kind == "cameras":
            data["shot"][0]["lens"] = value
        else:
            data["vector"]["tones"]["skin"] = value
        b, did, res = _build(root, copy.deepcopy(data))
        assert did == kind, res["stamps"].get("short")
        assert _build(root, copy.deepcopy(data))[1] == "unchanged"
        _as_whole(project, data)


def test_a_file_a_kept_stage_read_from_outside_changed_after_a_short_path_runs_that_stage(project):
    root = project[0]
    _build(root, _data())
    assert _build(root, _data(lens=60))[1] == "cameras"
    (root / "part.bin").write_bytes(b"another part")
    b, did, res = _build(root, _data(lens=60))
    assert did == "rule" and b.stages[b.first] == "bake" and "part.bin" in b.why


def test_a_file_a_restored_stage_read_changed_after_a_short_path_runs_from_it(project):
    root = project[0]
    _build(root, _data())
    assert _build(root, _data(skin="#ffffff"))[1] == "looks"
    (root / "motion.vmd").write_bytes(b"another motion")
    b, did, res = _build(root, _data(skin="#ffffff"))
    assert did == "rule" and b.stages[b.first] == "pose"


def test_a_build_that_takes_no_short_path_says_why_for_both_rules(project):
    root = project[0]
    _build(root, _data())
    d = _data(lens=60)
    d["pose"]["a"]["t"] = 2.0
    b, did, res = _build(root, d)
    assert did == "rule"
    why = res["stamps"]["short"]
    assert why["taken"] is False
    assert why["why"] == ("cameras: the tables changed are not [[shot]] alone: pose, shot; "
                          "looks: tables other than a look's changed: pose")


def test_a_short_path_refused_by_a_read_names_the_read(project):
    root = project[0]
    _build(root, _data())
    (root / "part.bin").write_bytes(b"another part")
    b, did, res = _build(root, _data(lens=60))
    assert did == "rule" and b.stages[b.first] == "shots"
    why = res["stamps"]["short"]["why"]
    assert why.startswith("cameras: a read is not as it was (bake: file ") and "part.bin" in why
    assert why.endswith("; looks: [[shot]] changed in more than its looks")
