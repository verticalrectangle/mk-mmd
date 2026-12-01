"""`mk build` with nothing changed answers the last build's report without starting Blender (mkmmd.core.buildstamp), and
a change to anything the build read builds again. Real builds of a tiny project; skipped without Blender."""
import json
import os
from pathlib import Path

import pytest

from mkmmd import config as CFG
from mkmmd.cli import main as MAIN
from mkmmd.core import buildstamp as BS


def have_blender():
    try:
        return Path(CFG.load()["blender"]).exists() and not os.environ.get("MK_SKIP_BLENDER_TESTS")
    except Exception:  # noqa: BLE001
        return False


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

[pose.mq]
feet = "floor"
lean = {lean}

[[shot]]
name = "wide"
from = 0.0
to = 1.0
at = [0.0, -4.0, 1.2]
look = [0.0, 0.0, 1.0]
"""


def cli(argv, capsys):
    with pytest.raises(SystemExit) as e:
        MAIN.main(argv)
    return e.value.code, json.loads(capsys.readouterr().out)


@pytest.fixture(scope="module")
def mannequin(tmp_path_factory):
    d = tmp_path_factory.mktemp("mannequin")
    (d / "m.toml").write_text('[model]\nname = "mq"\nparts = ["mannequin", "mannequin_hair"]\n'
                              f'out = "{d / "out"}"\n[model.needs]\nmannequin = []\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        MAIN.main(["model", "build", str(d / "m.toml"), "--no-cache"])
    assert e.value.code == 0
    return d / "out" / "mq.pmx", d / "out" / "mq.rig.json"


def test_an_unchanged_build_is_not_run_again_and_a_change_to_what_it_read_is(tmp_path, mannequin, capsys):
    pmx, rig = mannequin
    toml = tmp_path / "mk.toml"
    toml.write_text(TOML.format(pmx=pmx, rig=rig, lean=3), encoding="utf-8")
    argv = ["build", "--project", str(tmp_path)]
    code, first = cli(argv, capsys)
    assert code == 0, first.get("error")
    assert "unchanged" not in first and "reads" not in first
    stamp = json.loads(BS.path(tmp_path / ".mk" / "cache", tmp_path / "build" / "t.blend").read_text())
    files = set(stamp["files"])
    assert str(pmx) in files and str(rig) in files                         # the model and its rig were read
    assert any(f.endswith(os.path.join("mkmmd", "blender", "build", "pose.py")) for f in files)   # the code that ran
    assert not any(f.startswith(str(tmp_path / ".mk")) or f.startswith(str(tmp_path / "build")) for f in files)
    assert {"cast", "pose", "shot"} <= set(stamp["tables"]) and not {"fx", "post", BS.ALL} & set(stamp["tables"])
    assert stamp["derived"].keys() == {"cut"}                              # the shots and the bake read the cut's plan

    code, again = cli(argv, capsys)                                        # nothing changed: Blender is not started
    assert code == 0 and again["unchanged"]["built"] == first["seconds"]
    assert again["stages"] == first["stages"] and again["seconds"] < 5

    toml.write_text(TOML.format(pmx=pmx, rig=rig, lean=4), encoding="utf-8")   # the job changed
    code, third = cli(argv, capsys)
    assert code == 0 and "unchanged" not in third

    toml.write_text(TOML.format(pmx=pmx, rig=rig, lean=4) + '\n[post]\ncrf = 18\n\n[[fx]]\nkind = "tint"\nfrom = 0.0\n'
                    'to = 0.5\ncolor = "#FF0000"\n', encoding="utf-8")   # tables no stage reads, a tint the cut takes
    code, fx = cli(argv, capsys)                                           # nothing from
    assert code == 0 and "unchanged" in fx and fx["stages"]["shots"]["_cut_effects"]["fx"][0]["kind"] == "tint"

    st = os.stat(rig)                                                      # an input touched, the same content
    os.utime(rig, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    code, fourth = cli(argv, capsys)
    assert code == 0 and "unchanged" in fourth

    code, forced = cli(argv + ["--force"], capsys)
    assert code == 0 and "unchanged" not in forced
    os.utime(tmp_path / "build" / "t.blend")                               # the scene saved again by someone else
    code, fifth = cli(argv, capsys)
    assert code == 0 and "unchanged" not in fifth
