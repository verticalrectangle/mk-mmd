"""The Blender backend's bake through the native assembler (mkmmd/blender/build/bake_native.py): the plan it makes,
without Blender; and a member build under it (a real build of a tiny project, skipped without Blender)."""
import os
import shutil

import numpy as np
import pytest

from mkmmd.native import build as NB

NB.blender_stubs()
from mkmmd.blender.build import bake_native as BN  # noqa: E402
from test_build_camera import cli, have_blender, mannequin, same_bake  # noqa: E402,F401 - the fixture
from test_build_member import TOML as MEMBER_TOML  # noqa: E402


def test_shared_meshes_dumped_once_per_data_and_groups():
    where, dumps = BN.mesh_plan([
        ("body", "MESH", "Body", ["hip", "leg"]),
        ("cam", "CAMERA", None, ()),
        ("copy", "MESH", "Body", ["hip", "leg"]),         # same data, same groups: shares the dump
        ("other_groups", "MESH", "Body", ["leg", "hip"]),   # group indices differ: a dump of its own
        ("cup", "MESH", "Cup", []),
    ])
    assert dumps == [("body", "meshes/000"), ("other_groups", "meshes/001"), ("cup", "meshes/002")]
    assert where == {"body": "meshes/000", "copy": "meshes/000", "other_groups": "meshes/001", "cup": "meshes/002"}


@pytest.mark.parametrize("n", [1, 2, 9, 240, 2741])
def test_fit_frames_are_blenders(n):
    check, fit = BN.fit_frames(n)
    assert check == sorted({0, n // 2, n - 1})
    want = sorted({int(round(x)) for x in np.linspace(0, n - 1, 10)[1:-1]} - set(check))
    assert fit == want and not set(fit) & set(check) and all(0 <= k < n for k in fit)


def test_assemble_job_reads_the_capture_as_one_part_named_as_the_scene(tmp_path):
    out = str(tmp_path / "song.bake")
    work = BN.work_dir(out)
    job = BN.assemble_job(work, "/proj", "/proj/.mk/cache", clip=True)
    cap = os.path.join(work, "capture")
    assert job["scene"] == os.path.join(cap, "scene") and job["parts"] == [cap]
    assert job["borrow"] == os.path.join(cap, "blender")
    assert job["maps"] == [{}] and job["handed"] == {"meshes": [], "materials": []}
    assert job["clip"] is True and job["project"] == "/proj"
    assert job["bend"] is False                           # the fit Blender made, from borrow, not mkr-rig bend
    assert os.path.dirname(job["out"]) == work            # clip.json lands in the work folder, not beside the bake
    assert job["cache"] == "/proj/.mk/cache"
    assert BN.assemble_job(work, "/proj", "/proj/.mk/cache", clip=None)["clip"] is False


def test_part_meta_is_a_scene_part():
    meta = BN.part_meta("song", ["a", "b"], {"a": "meshes/000"}, 7)
    assert meta["kind"] == "scene" and meta["objects"] == ["a", "b"] and meta["meshes"] == {"a": "meshes/000"}
    assert meta["renamed"] == {} and meta["materials"] == "by_name" and meta["format"] == 7


@pytest.mark.skipif(not have_blender(), reason="Blender not available")
def test_a_member_build_bakes_whole_through_the_native_bake_as_a_whole_build_does(tmp_path, mannequin, capsys):
    """New with the native bake join (the default baker): the walk's partial (test_build_member, `--baker blender`)
    saves Blender's frames, which are mkr-rig's here, so a change to one member's tables bakes whole and says so."""
    pmx, rig = mannequin
    root = tmp_path / "p"
    root.mkdir()
    toml, bake = root / "mk.toml", root / "build" / "t.bake"

    def build(force=False, lean=3):
        toml.write_text(MEMBER_TOML.format(pmx=pmx, rig=rig, lean=lean, lean_r=2, fps=6), encoding="utf-8")
        code, out = cli(["build", "--project", str(root)] + (["--force"] if force else []), capsys)
        assert code == 0, out.get("error")
        return out

    assert "member" not in build()
    made = build(lean=5)
    assert made["member"] == {"name": "mq", "bake": "whole (native)"}, made.get("member")
    assert made["stages"]["bake"]["baker"] == "native"
    shutil.copytree(bake, tmp_path / "made" / "t.bake")
    assert "member" not in build(force=True, lean=5)                    # a whole build of the same mk.toml
    assert same_bake(tmp_path / "made" / "t.bake", bake) == []
