"""The native build's loop (mkmmd.native.build) on a tiny project, its stages stood in for: the order, `mk build
--native`'s --until / --skip, the stage dumps, a failing stage's report; no Blender, no bed."""
import json

import pytest

from mkmmd.cli import main as MAIN
from mkmmd.native import build as NB

TOML = """[project]
name = "t"
fps = 30
frame0 = 31
duration = 1.0
blend = "build/t.blend"

[[output]]
name = "main"
size = [64, 48]
"""


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("MK_CACHE", str(tmp_path / "mkcache"))
    monkeypatch.delenv("MK_STAGE_DUMPS", raising=False)
    monkeypatch.delenv("MK_PARTS", raising=False)
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mk.toml").write_text(TOML, encoding="utf-8")
    return root


@pytest.fixture
def ran(monkeypatch):
    """The stages run, in order; a stage named in `ran.fail` raises."""
    class Ran(list):
        fail = set()
    got = Ran()

    def stage(ctx, st):
        got.append(st)
        if st in got.fail:
            raise RuntimeError(f"{st} cannot")
        return {"did": st}
    monkeypatch.setattr(NB, "_module_stage", stage)
    for st in ("clip", "bake"):
        monkeypatch.setitem(NB.DO, st, stage)
    return got


def job(root, stages):
    from mkmmd.project import Project
    return {"project": Project.load(root).to_job(), "config": {"python": None, "assets": None},
            "args": {"stages": stages, "out": "build/t.blend", "cache": str(root / ".mk/cache")}}


def cli(argv, capsys):
    with pytest.raises(SystemExit) as e:
        MAIN.main(argv)
    return e.value.code, json.loads(capsys.readouterr().out)


def test_stages_run_in_the_builds_order_whatever_order_they_are_asked_in(proj, ran):
    res = NB.build(job(proj, ["keys", "scene", "pose", "sets"]))
    assert ran == ["scene", "sets", "pose", "keys"]
    assert list(res["stages"]) == ["scene", "sets", "pose", "keys"]
    assert all(isinstance(r["seconds"], float) for r in res["stages"].values())
    assert "failed" not in res and res["native"] is True


def test_a_failing_stage_stops_the_build_and_is_named_with_why(proj, ran):
    ran.fail = {"pose"}
    res = NB.build(job(proj, ["scene", "sets", "pose", "motion"]))
    assert ran == ["scene", "sets", "pose"]
    assert list(res["stages"]) == ["scene", "sets"]
    assert res["failed"] == {"stage": "pose", "error": "RuntimeError: pose cannot", "refusal": False}


def test_an_unknown_stage_is_refused():
    with pytest.raises(ValueError, match="no stage 'posing'"):
        NB.run(None, ["posing"])


def test_the_dumps_hold_every_finished_stages_scene_file_and_line(proj, ran, tmp_path, monkeypatch):
    dumps = tmp_path / "dumps"
    monkeypatch.setenv("MK_STAGE_DUMPS", str(dumps))
    ran.fail = {"pose"}
    NB.build(job(proj, ["scene", "sets", "pose"]))
    assert sorted(p.name for p in dumps.iterdir()) == ["00_scene", "01_sets", "stages.jsonl"]
    assert (dumps / "01_sets/scene.json").is_file()
    lines = [json.loads(x) for x in (dumps / "stages.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in lines] == ["scene", "sets"]
    assert lines[1]["report"] == ["did"] and lines[1]["native"] is True and lines[1]["project"] == str(proj)


def test_dumps_without_scenes_write_the_lines_only(proj, ran, tmp_path, monkeypatch):
    dumps = tmp_path / "dumps"
    monkeypatch.setenv("MK_STAGE_DUMPS", str(dumps))
    monkeypatch.setenv("MK_STAGE_DUMPS_SCENES", "0")
    NB.build(job(proj, ["scene", "sets"]))
    assert [p.name for p in dumps.iterdir()] == ["stages.jsonl"]


def test_the_save_writes_the_scene_file_where_the_blend_would_go(proj, ran):
    res = NB.build(job(proj, ["scene", "save"]))
    out = res["stages"]["save"]["out"]
    assert out == str(proj / "build/t.scene")
    doc = json.loads((proj / "build/t.scene/scene.json").read_text())
    assert doc["file"] == str(proj / "build/t.blend")          # as Blender's dump names the saved .blend
    assert not (proj / "build/t.blend").exists()


def test_the_clip_without_the_bake_is_refused_natively(proj, monkeypatch, ran):
    monkeypatch.setitem(NB.DO, "clip", NB._clip)
    res = NB.build(job(proj, ["scene", "clip", "save"]))
    assert res["failed"]["stage"] == "clip" and "NotImplementedError" in res["failed"]["error"]


@pytest.fixture
def blender(monkeypatch):
    """`mk build` in auto mode, Blender's build stood in for: the jobs it was given."""
    from mkmmd.cli import build as CB
    monkeypatch.setenv("MK_BUILD", "auto")
    jobs = []

    def run(op, job, **kw):
        jobs.append(job)
        return {"stages": {}, "log": []}
    monkeypatch.setattr(CB.bridge, "run", run)
    return jobs


def test_a_backend_the_user_config_misnames_is_refused(proj, capsys, monkeypatch):
    monkeypatch.setenv("MK_BUILD", "fast")
    code, out = cli(["build", "--project", str(proj)], capsys)
    assert code != 0 and "MK_BUILD" in out["error"] and "'fast'" in out["error"]


def test_auto_builds_natively_what_the_native_side_takes(proj, ran, blender, capsys):
    code, out = cli(["build", "--project", str(proj), "--until", "sets", "--skip", "bake"], capsys)
    assert code == 0 and out["native"] is True and blender == []


def test_auto_gives_a_project_the_native_side_refuses_before_building_to_blender_in_one_line(
        proj, ran, blender, capsys, monkeypatch):
    monkeypatch.setattr(NB, "refusal", lambda job: ("cloth", "Blender's cloth simulation"))
    with pytest.raises(SystemExit):
        MAIN.main(["build", "--project", str(proj), "--force"])
    err = capsys.readouterr().err
    assert ran == [] and len(blender) == 1
    assert "native refuses cloth: Blender's cloth simulation" in err


def test_auto_rebuilds_in_blender_from_the_start_after_a_refusal_while_building(proj, ran, blender, capsys,
                                                                                 monkeypatch):
    def stage(ctx, st):
        ran.append(st)
        if st == "props":
            raise NotImplementedError("a prop kind")
    monkeypatch.setattr(NB, "_module_stage", stage)
    with pytest.raises(SystemExit):
        MAIN.main(["build", "--project", str(proj), "--force"])
    assert ran == ["scene", "sets", "props"] and blender[0]["stages"][0] == "scene"
    assert "native refused props: NotImplementedError: a prop kind" in capsys.readouterr().err


def test_auto_does_not_hand_a_table_error_to_blender(proj, ran, blender, capsys):
    ran.fail = {"sets"}
    code, out = cli(["build", "--project", str(proj)], capsys)
    assert code == 1 and out["failed"]["stage"] == "sets" and blender == []


def test_auto_leaves_the_build_to_blender_in_one_line_where_the_native_library_is_not_built(
        proj, ran, blender, capsys, monkeypatch, tmp_path):
    from mkmmd.native import rig
    monkeypatch.setattr(rig, "_lib", None)
    monkeypatch.setenv("MK_RIG_LIB", str(tmp_path / "libmkr_rig.so"))
    with pytest.raises(SystemExit):
        MAIN.main(["build", "--project", str(proj), "--force"])
    err = capsys.readouterr().err
    assert ran == [] and len(blender) == 1
    assert "the native build is not built here: mkr-rig library not found" in err


def test_what_opens_the_scene_in_blender_refuses_a_project_built_natively_since(proj, ran, capsys):
    from mkmmd.cli.common import UsageError, scene_path
    from mkmmd.project import Project
    blend = proj / "build/t.blend"
    blend.parent.mkdir()
    blend.write_bytes(b"an older Blender build")
    p = Project.load(proj)
    assert scene_path(None, p, blender="mk serve") == blend
    assert NB.build(job(proj, ["scene", "save"])).get("failed") is None
    with pytest.raises(UsageError, match="mk serve opens the scene in Blender.*mk build --blender"):
        scene_path(None, p, blender="mk serve")
    assert scene_path(None, p) == blend and scene_path(str(blend), p, blender="mk serve") == blend


def test_mk_build_native_honours_until_and_skip_and_exits_1_on_a_failure(proj, ran, capsys):
    code, out = cli(["build", "--native", "--project", str(proj), "--until", "pose", "--skip", "sets",
                     "--skip", "bake"], capsys)
    assert code == 0
    assert ran == ["scene", "props", "vehicles", "cast", "pose", "clip"]
    assert list(out["stages"]) == ran + ["save"]
    ran.clear()
    ran.fail = {"cast"}
    code, out = cli(["build", "--native", "--project", str(proj)], capsys)
    assert code == 1 and out["failed"]["stage"] == "cast"


def test_the_one_stage_form_runs_some_stages_from_a_scene_file_and_saves_it(proj, ran, tmp_path, capsys):
    out = tmp_path / "out"
    NB.main([str(proj), "-", str(out), "--stage", "sets", "--stage", "scene", "--dumps", str(tmp_path / "d")])
    rep = json.loads(capsys.readouterr().out)
    assert ran == ["scene", "sets"]
    assert rep["stage"] == ["sets", "scene"] and set(rep["report"]) == {"scene", "sets"}
    assert (out / "scene.json").is_file() and (tmp_path / "d/01_sets/scene.json").is_file()
    ran.clear()
    NB.main([str(proj), str(out), str(tmp_path / "out2"), "--stage", "pose"])
    rep = json.loads(capsys.readouterr().out)
    assert ran == ["pose"] and rep["stage"] == "pose" and rep["report"] == {"did": "pose"}


def test_the_state_a_run_keeps_comes_back_with_its_datablocks_by_name(proj, tmp_path, monkeypatch, capsys):
    seen = {}

    def stage(ctx, st):
        if st == "scene":
            ctx.thing = {"coll": ctx.sc.make("collection", "Cast"), "n": [1, 2]}
            ctx.handle = ctx.sc                                 # a handle that is no datablock: not kept, named
        else:
            seen["thing"] = ctx.thing
    monkeypatch.setattr(NB, "_module_stage", stage)
    state = tmp_path / "state.pkl"
    NB.main([str(proj), "-", str(tmp_path / "a"), "--stage", "scene", "--state-out", str(state)])
    rep = json.loads(capsys.readouterr().out)
    assert "thing" in rep["state"]["kept"] and "handle" in rep["state"]["not_kept"]
    NB.main([str(proj), str(tmp_path / "a"), str(tmp_path / "b"), "--stage", "pose", "--state-in", str(state)])
    capsys.readouterr()
    assert seen["thing"]["n"] == [1, 2] and seen["thing"]["coll"].name == "Cast"


def test_the_shipped_start_reads_into_the_native_model_and_saves_back_unchanged(tmp_path):
    from mkmmd.native.scn_native import Scene
    out = tmp_path / "start"
    Scene.read(NB.START).save(str(out))
    a = json.loads((tmp_path / "start/scene.json").read_text(encoding="utf-8"))
    b = json.loads(open(f"{NB.START}/scene.json", encoding="utf-8").read())
    assert a == b
    for k, arr in b["arrays"].items():
        assert (out / arr["file"]).read_bytes() == open(f"{NB.START}/{arr['file']}", "rb").read()


def test_mk_render_takes_its_built_scene_and_its_time_from_the_last_build(proj):
    import os
    from mkmmd.cli import render as R
    from mkmmd.cli.common import UsageError
    from mkmmd.project import Project
    p = Project.load(proj)
    with pytest.raises(UsageError, match="no built scene"):
        R.built_scene(p)
    (proj / "build/t.scene").mkdir(parents=True)
    rec = proj / "build/t.scene" / NB.BUILD_RECORD
    rec.write_text("{}")
    os.utime(rec, (1000, 1000))
    assert R.built_scene(p) == ("native", str(proj / "build/t.scene"), 1000)       # native, no .blend: the record's time
    blend = proj / "build/t.blend"
    blend.write_bytes(b"")
    os.utime(blend, (2000, 2000))
    assert R.built_scene(p) == ("blender", str(blend), 2000)                        # a Blender build after it
    os.utime(rec, (3000, 3000))
    assert R.built_scene(p)[0::2] == ("native", 3000)                                # a native build after that


def test_baking_again_takes_a_props_part_kept_from_another_place_and_scale_but_not_another_card(proj):
    """`mk build --bake` after a prop's `scale` (or `at`) changed: the part is kept (its key leaves out what places it),
    so it holds the table it was made from, which placed it elsewhere; the bake's context takes it. A part made from
    another card is still refused."""
    from types import SimpleNamespace
    (proj / "mk.toml").write_text(TOML + '\n[[prop]]\nname = "table"\ncard = "library:paper_cafe_table"\n'
                                  'at = [0.0, -0.5, 0.0]\nscale = 1.065\n', encoding="utf-8")
    parts = proj / "parts"

    def made(table):
        (parts / "prop_table").mkdir(parents=True, exist_ok=True)
        (parts / "prop_table" / "part.json").write_text(json.dumps(
            {"root": "table", "table": table, "card": {"size": [0.48, 0.48, 0.69]},
             "measure": {"local_bounds": [[-0.24, -0.24, 0.0], [0.24, 0.24, 0.69]], "local_layers": []}}))
        sc = SimpleNamespace(objects={"table": SimpleNamespace(name="table")}, part_origin={}, mesh_dirs={},
                             filepath="")
        return NB.context(str(proj), sc, parts=str(parts), config_={"python": None, "assets": None})

    ctx = made({"name": "table", "card": "library:paper_cafe_table", "at": [0.0, -0.4, 0.0]})
    assert ctx.props["table"].card["size"] == [0.48, 0.48, 0.69]
    with pytest.raises(ValueError, match="another table"):
        made({"name": "table", "card": "library:paper_cafe_chair", "at": [0.0, -0.5, 0.0], "scale": 1.065})
