"""A change to a look alone (a `[[vector.materials]]` rule's `nearer`, a key of every shot's `cutout`, a tone's colour)
is made on the scene the last build saved (mkmmd.blender.build.relook): the looks normalised again, bake.json's
records of them written, the scene saved; what comes out is what a whole build of the same mk.toml makes, to the bit:
the bake's files and the saved scene's shot table, markers and cameras. A look change with a camera change beside it
is a whole build. Real builds of a tiny project; skipped without Blender."""
import json
import shutil

import pytest

from mkmmd.core import buildstamp as BS
from test_build_camera import TOML, camera_keys, cli, have_blender, mannequin, same_bake  # noqa: F401 - the fixture

pytestmark = pytest.mark.skipif(not have_blender(), reason="Blender not available")

LOOK = """
[vector.tones]
skin = {{ lit = "{lit}", shade = "overlay" }}

[[vector.materials]]
match = ["*"]
tone = "skin"
group = "body"
{nearer}
"""


def test_a_look_change_is_made_on_the_saved_scene_as_a_whole_build_makes_it(tmp_path, mannequin, capsys):
    pmx, rig = mannequin
    root = tmp_path / "p"
    root.mkdir()
    toml, blend, bake = root / "mk.toml", root / "build" / "t.blend", root / "build" / "t.bake"
    argv = ["build", "--project", str(root)]

    def build(force=False, lens=35, lit="surface", nearer="", cutout="fps = 8"):
        text = TOML.format(pmx=pmx, rig=rig, lens=lens, cut=0.5, x=1.0, extra=LOOK.format(lit=lit, nearer=nearer))
        text = text.replace("\n[[shot]]\n", "\n[[shot]]\nstyle = \"vector\"\ncutout = { " + cutout + " }\n")
        toml.write_text(text, encoding="utf-8")
        code, out = cli(argv + (["--force"] if force else []), capsys)
        assert code == 0, out.get("error")
        return out

    first = build()
    assert "looks" not in first and "unchanged" not in first
    stamp = json.loads(BS.path(root / ".mk" / "cache", blend).read_text())
    assert stamp["look"] == {"owned": {}} and stamp["by"]["vector"] == ["shots"]

    changes = ((dict(nearer="nearer = 0.25"), ["vector"]),                       # a rule's nearer added
               (dict(nearer="nearer = 0.25", cutout="fps = 8, lift = 2.5"), ["shot"]),   # a key in every cutout
               (dict(nearer="nearer = 0.25", cutout="fps = 8, lift = 2.5", lit="love"), ["vector"]))   # a tone
    for i, (change, tables) in enumerate(changes):
        made = build(**change)                                          # the looks made on the saved scene
        assert made.get("looks", {}).get("tables") == tables, made.get("looks")
        assert (bake / "bake.json").stat().st_mtime >= blend.stat().st_mtime   # `mk render` draws from this bake
        assert "unchanged" in build(**change)                           # and stamped
        keep = tmp_path / f"made_{i}"
        shutil.copytree(bake, keep / "t.bake")
        shutil.copy2(blend, keep / "t.blend")
        whole = build(force=True, **change)                             # a whole build of the same mk.toml
        assert "looks" not in whole
        assert same_bake(keep / "t.bake", bake) == []
        assert camera_keys(keep / "t.blend", keep) == camera_keys(blend, tmp_path)

    last = changes[-1][0]
    assert "looks" not in build(**dict(last, lit="gold", lens=40))   # a look and a camera: a whole build
