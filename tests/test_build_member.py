"""A change to one cast member's tables alone (a key of `[pose.<m>]`, a `[[stepped]]` window of hers) builds every stage
and bakes with only what she reaches evaluated on the frames, the rest of the bake's readings kept from the last one
(mkmmd.blender.build.partial): what comes out is what a whole build of the same mk.toml makes, to the bit. The other
member is held on twos too and a camera looks at her, so a reading kept that should not have been shows. A change to
two members' tables is a whole build. Real builds of a tiny project; skipped without Blender. Blender's walk
(`--baker blender`) is the bake that has a partial; under the native bake join a member build bakes whole
(test_bake_join)."""
import shutil

import pytest

from test_build_camera import cli, have_blender, mannequin, same_bake  # noqa: F401 - the fixture

pytestmark = pytest.mark.skipif(not have_blender(), reason="Blender not available")

TOML = """[project]
name = "t"
fps = 30
frame0 = 31
duration = 1.0
blend = "build/t.blend"

[[output]]
name = "16x9"
size = [320, 180]

[[cast]]
name = "mq"
pmx = "{pmx}"
rig = "{rig}"
yaw = 90

[[cast]]
name = "mr"
pmx = "{pmx}"
rig = "{rig}"
at = [1.2, 0.5, 0.0]
yaw = -90

[pose.mq]
feet = "floor"
lean = {lean}

[pose.mr]
feet = "floor"
lean = {lean_r}

[perform.mq]
walk = {{ steps = [0.2, 0.5, 0.8], stride = 0.5 }}

[[stepped]]
from = 0.1
to = 1.0
cast = "mq"
fps = {fps}

[[stepped]]
from = 0.0
to = 1.0
cast = "mr"
fps = 6

[[shot]]
name = "a"
from = 0.0
to = 0.5
at = [0.0, -4.0, 1.2]
look = "cast:mq.head"

[[shot]]
name = "b"
from = 0.5
to = 1.0
at = [1.5, -3.0, 1.0]
look = "cast:mr.head"
"""


def test_a_change_to_one_members_tables_bakes_what_she_reaches_as_a_whole_build_does(tmp_path, mannequin, capsys):
    pmx, rig = mannequin
    root = tmp_path / "p"
    root.mkdir()
    toml, bake = root / "mk.toml", root / "build" / "t.bake"
    argv = ["build", "--project", str(root), "--baker", "blender"]

    def build(force=False, lean=3, lean_r=2, fps=6):
        toml.write_text(TOML.format(pmx=pmx, rig=rig, lean=lean, lean_r=lean_r, fps=fps), encoding="utf-8")
        code, out = cli(argv + (["--force"] if force else []), capsys)
        assert code == 0, out.get("error")
        return out

    assert "member" not in build()
    for i, change in enumerate((dict(lean=5), dict(lean=5, fps=4))):     # her pose, then her stepped window
        made = build(**change)
        assert made["member"]["name"] == "mq" and made["member"]["live"] > 0, made.get("member")
        keep = tmp_path / f"made_{i}"
        shutil.copytree(bake, keep / "t.bake")
        assert "member" not in build(force=True, **change)              # a whole build of the same mk.toml
        assert same_bake(keep / "t.bake", bake) == []
    assert "member" not in build(lean=6, lean_r=4, fps=4)                # two members changed: a whole build
