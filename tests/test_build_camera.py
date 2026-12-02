"""A change to some shots' cameras alone is made on the scene the last build saved (mkmmd.blender.build.recamera): the
cameras made again from what the build's shots stage read, their clip ranges and their rows of the bake, and what
comes out is what a whole build of the same mk.toml makes, to the bit: the bake's files, and every camera's keys in
the saved scene. Her walk is held on twos after the shots stage (stepped), so a camera that read her again on the
built scene would aim elsewhere. A light aimed at the camera makes a camera change a whole build. Real builds of a
tiny project; skipped without Blender."""
import filecmp
import json
import os
import re
import shutil
import subprocess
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

[[output]]
name = "9x16"
size = [180, 320]

[[cast]]
name = "mq"
pmx = "{pmx}"
rig = "{rig}"
yaw = 90

[pose.mq]
feet = "floor"

[perform.mq]
walk = {{ steps = [0.2, 0.5, 0.8], stride = 0.5 }}

[[stepped]]
from = 0.1
to = 1.0
cast = "mq"
fps = 6

[[shot]]
name = "a"
from = 0.0
to = {cut}
at = [0.0, -4.0, 1.2]
look = "cast:mq.head"
lens = {lens}
dof = {{ focus = "cast:mq", fstop = 2.8, offset = 0.05 }}

[[shot]]
name = "b"
from = {cut}
to = 1.0
at = [1.5, -3.0, 1.0]
look = {{ cast = "mq", bone = "head", point = [0.0, 0.0, 1.5] }}
keys = [{{ t = {cut}, at = [1.5, -3.0, 1.0] }}, {{ t = 1.0, at = [{x}, -2.5, 1.1] }}]
{extra}"""

LIGHT = """
[[light]]
name = "key"
kind = "area"
power = 100
at = [1.0, -2.0, 2.5]
look = "camera"
"""

KEYS = r'''
import json, sys
import bpy
import numpy as np
out = {}
for ob in sorted((o for o in bpy.data.objects if o.type == "CAMERA"), key=lambda o: o.name):
    for owner in (ob, ob.data):
        ad = owner.animation_data
        for fc in (ad.action.fcurves if ad and ad.action else ()):
            kp = fc.keyframe_points
            co = np.empty(2 * len(kp))
            kp.foreach_get("co", co)
            mode = np.empty(len(kp), np.int32)
            kp.foreach_get("interpolation", mode)
            out[f"{ob.name} {fc.data_path}[{fc.array_index}]"] = [co.tolist(), mode.tolist()]
out["markers"] = [(m.name, m.frame, m.camera.name if m.camera else None) for m in bpy.context.scene.timeline_markers]
out["camera"] = bpy.context.scene.camera.name
out["shots"] = bpy.context.scene["mk_shots"]
json.dump(out, open(sys.argv[-1], "w"))
'''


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


def camera_keys(blend, tmp_path):
    """Every camera's keys (all of them, clip_start too), the markers, the scene camera and the shot table of a scene."""
    out = tmp_path / "keys.json"
    script = tmp_path / "keys.py"
    script.write_text(KEYS, encoding="utf-8")
    r = subprocess.run([CFG.load()["blender"], "-b", str(blend), "--python", str(script), "--", str(out)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(out.read_text())


def same_bake(a, b):
    """The files of two bakes that differ (bake.json with mmd_tools' per-run node names aside)."""
    differ = []
    names = sorted({str(p.relative_to(a)) for p in a.rglob("*") if p.is_file()} |
                   {str(p.relative_to(b)) for p in b.rglob("*") if p.is_file()})
    for n in names:
        pa, pb = a / n, b / n
        if n == "bake.json" and pa.exists() and pb.exists():
            ja, jb = (re.sub(r"mmd_bind-?\d+", "mmd_bind", p.read_text(encoding="utf-8")) for p in (pa, pb))
            if ja != jb:
                differ.append(n)
        elif not (pa.exists() and pb.exists() and filecmp.cmp(pa, pb, shallow=False)):
            differ.append(n)
    return differ


def test_a_camera_change_is_made_on_the_saved_scene_as_a_whole_build_makes_it(tmp_path, mannequin, capsys):
    pmx, rig = mannequin
    root = tmp_path / "p"
    root.mkdir()
    toml, blend, bake = root / "mk.toml", root / "build" / "t.blend", root / "build" / "t.bake"
    argv = ["build", "--project", str(root)]

    def build(force=False, **kw):
        spec = dict(lens=35, cut=0.5, x=1.0, extra="")
        spec.update(kw)
        toml.write_text(TOML.format(pmx=pmx, rig=rig, **spec), encoding="utf-8")
        code, out = cli(argv + (["--force"] if force else []), capsys)
        assert code == 0, out.get("error")
        return out

    first = build()
    assert "cameras" not in first and "unchanged" not in first
    stamp = json.loads(BS.path(root / ".mk" / "cache", blend).read_text())
    cam = stamp["camera"]
    assert cam["refused"] == [] and cam["touched"] == [] and stamp["by"]["shot"] == ["shots"]
    assert '"cast:mq.head"' in cam["points"] and os.path.isfile(cam["samples"])

    for change, shots in ((dict(lens=40), ["a"]), (dict(lens=40, cut=0.6, x=1.3), ["a", "b"])):
        made = build(**change)                                          # the cameras made on the saved scene
        assert made["cameras"]["shots"] == shots, made.get("cameras")
        assert sorted(made["cameras"]["made"]) == sorted(f"{s}@{o}" for s in shots for o in ("16x9", "9x16"))
        assert isinstance(made["cameras"]["clip"]["evaluated"], int)     # what can come into view, not the scene
        assert (bake / "bake.json").stat().st_mtime >= blend.stat().st_mtime   # `mk render` draws from this bake
        assert "unchanged" in build(**change)                           # and stamped
        keep = tmp_path / f"made_{len(shots)}"
        shutil.copytree(bake, keep / "t.bake")
        shutil.copy2(blend, keep / "t.blend")
        whole = build(force=True, **change)                             # a whole build of the same mk.toml
        assert "cameras" not in whole
        assert same_bake(keep / "t.bake", bake) == []
        assert camera_keys(keep / "t.blend", keep) == camera_keys(blend, tmp_path)

    build(lens=40, cut=0.6, x=1.3, extra=LIGHT)                         # a light aimed at the camera
    stamp = json.loads(BS.path(root / ".mk" / "cache", blend).read_text())
    assert stamp["camera"]["refused"] == ["a target names the camera (a light's look)"]
    assert "cameras" not in build(lens=45, cut=0.6, x=1.3, extra=LIGHT)    # a whole build
