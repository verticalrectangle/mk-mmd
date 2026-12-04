"""The bake's scene-level records (lit.view without its LUT, lit.film, lit.render, lit.eevee, lit.world, workbench)
from the scene file alone (mkmmd/native/settings.py) against the records bake_lit and bake wrote from Blender's values
for the same scene (mkr/mkr-rig/tests/blender/scene_cases.py: a world with nodes, a node group and keyed settings,
view settings with a curve and [look]'s base, render, EEVEE and shading values off their defaults)."""

import json
from pathlib import Path

import pytest

from mkmmd.native import settings as ST

DATA = Path(__file__).resolve().parents[1] / "mkr/mkr-rig/tests/data/scene"


def doc():
    return json.loads((DATA / "small/scene.json").read_text(encoding="utf-8"))


def test_records_equal_blenders():
    want = json.loads((DATA / "small_settings.json").read_text(encoding="utf-8"))
    got = ST.records(doc())
    for k, v in want.items():
        assert got[k] == v, k


def test_world_keyed_and_groups():
    got = ST.records(doc())
    assert got["world"]["keyed"] == ["mist_settings.start"]  # a keyed socket is carried per frame, not keyed
    assert list(got["world_groups"]) == ["SkyTint"]
    assert got["view"]["exposure"] == 0.5  # [look]'s base, not the view settings' 0.3


def test_no_world():
    d = doc()
    d["scene"]["world"] = None
    assert ST.records(d)["world"] is None


def test_old_dump_refused():
    d = doc()
    del d["scene"]["eevee"]
    with pytest.raises(ST.SettingsError, match="eevee"):
        ST.records(d)
