"""The part maker (mkmmd/native/partmaker.py) and the native `sc.part`'s cached path: a fresh part is taken with no
Blender, a missing or stale one goes to the maker; through Blender (skipped without it): a part made, made again to the
same bytes, a maker's error named by its part, the Blender gone after `close` and after its parent dies."""
import json
import os
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from mkmmd.native import parts as NP
from mkmmd.native import partmaker as PM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSIONS = {"blender": "4.2.3", "mmd_tools": None}


class Refuses:
    """A part maker that must not be asked."""

    def __init__(self):
        self.asked = []

    def make(self, kind, name, build, args=(), kw=None, table=None, files=(), palette=None, makers=(), folder=None,
             sc=None):
        self.asked.append((kind, name, folder))
        meta = {"format": NP.FORMAT, "kind": kind, "name": name, "key": "made", "code_reach": [],
                "versions": VERSIONS, "returns": {"$tuple": [2, "made"]}}
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "part.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        return meta


def _scene(tmp_path, maker):
    from mkmmd.native import build as NB
    from mkmmd.native.scn_native import Scene
    return Scene.read(NB.START, ctx=SimpleNamespace(part_maker=maker), parts_dir=str(tmp_path))


def _clock(sc):
    s = sc.m.scene
    return {"frame_start": s.frame_start, "frame_end": s.frame_end, "fps": s.render.fps,
            "fps_base": s.render.fps_base, "frame0": float(s["mk_frame0"]) if "mk_frame0" in s else None,
            "frame": sc.frame_current}


def test_a_fresh_part_is_taken_without_the_maker_and_a_stale_one_goes_to_it(tmp_path):
    maker = Refuses()
    sc = _scene(tmp_path, maker)
    table = {"size": (1, 2), "look": "x"}                       # a tuple: keyed as the maker's JSON has it (a list)
    key = NP.key("data", json.loads(json.dumps(table)), NP.code_of([]), (), None, _clock(sc), VERSIONS)
    (tmp_path / "data_v").mkdir()
    (tmp_path / "data_v" / "part.json").write_text(json.dumps(
        {"format": NP.FORMAT, "kind": "data", "name": "v", "key": key, "code_reach": [], "versions": VERSIONS,
         "returns": {"$tuple": [1, "cached"]}}))
    assert sc.part("data", "v", "pkg.mod:fn", table=table) == (1, "cached")
    assert maker.asked == []
    assert sc.part("data", "v", "pkg.mod:fn", table=dict(table, look="y")) == (2, "made")
    assert maker.asked == [("data", "v", str(tmp_path / "data_v"))]


class _Obj:
    ID_TYPE = "OBJECT"

    def __init__(self, name):
        self.name = name


def test_a_request_names_its_dependencies_made_by_the_maker_and_refuses_others(tmp_path):
    ctx = SimpleNamespace(project={"name": "t"}, cache=str(tmp_path))
    m = PM.Maker(ctx)
    sc = SimpleNamespace(part_origin={("objects", "arm.001"): ("model", "m", "arm")})
    dep = tmp_path / "parts" / "model_m"
    dep.mkdir(parents=True)
    (dep / "part.json").write_text(json.dumps({"key": "k1", "request": {"build": "a:b", "args": [], "kw": {}}}))
    req = m.request("motion", "x", "mod:fn", (sc, ctx, _Obj("arm.001"), _Obj("free"), (1, 2)), table={"t": (3,)},
                    sc=sc)
    assert req["args"] == [{"$sc": 1}, {"$ctx": 1}, {"$id": ["objects", "arm"], "$from": ["model", "m"]},
                           {"$id": ["objects", "free"]}, {"$tuple": [1, 2]}]
    assert req["table"] == {"t": [3]}
    assert req["deps"] == [{"kind": "model", "name": "m", "key": "k1", "build": "a:b", "args": [], "kw": {}}]
    (dep / "part.json").write_text(json.dumps({"key": "k1"}))
    with pytest.raises(PM.PartError, match="model 'm'"):
        m.request("motion", "x", "mod:fn", (_Obj("arm.001"),), sc=sc)


def test_close_without_a_part_starts_nothing(tmp_path):
    m = PM.Maker(SimpleNamespace(project={}, cache=str(tmp_path)))
    m.close()
    assert m.stats["processes"] == 0 and m.proc is None


# ------------------------------------------------------------------------------------------------ through Blender
def _blender():
    from mkmmd import config as CFG
    try:
        return os.path.exists(CFG.load()["blender"])
    except Exception:  # noqa: BLE001 - no config: no Blender
        return False


blender = pytest.mark.skipif(not _blender(), reason="no Blender")


def _ctx(tmp_path):
    return SimpleNamespace(project={"name": "t", "root": str(tmp_path), "fps": 30.0, "frame0": 1, "duration": 1.0,
                                    "data": {}}, cache=str(tmp_path / "cache"))


def _gone(pid, within=60.0):
    t = time.time()
    while time.time() - t < within:
        try:
            with open(f"/proc/{pid}/stat") as fh:
                if fh.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.2)
    return False


@blender
def test_a_part_made_twice_is_the_same_bytes_and_an_error_names_its_part(tmp_path):
    with PM.Maker(_ctx(tmp_path)) as m:
        a = tmp_path / "a"
        meta = m.make("data", "v", "mkmmd.blender.part_dump:versions", folder=str(a))
        assert meta["returns"]["blender"].startswith("4.2")
        first = (a / "part.json").read_bytes()
        m.make("data", "v", "mkmmd.blender.part_dump:versions", folder=str(a))
        assert (a / "part.json").read_bytes() == first
        with pytest.raises(PM.PartError, match="part prop 'broken'"):
            m.make("prop", "broken", "mkmmd.blender.part_dump:measure", (None,), folder=str(tmp_path / "b"))
        m.make("data", "w", "mkmmd.blender.part_dump:versions", folder=str(tmp_path / "w"))   # still serving
        pid = m.proc.pid
        assert m.stats["processes"] == 1 and len(m.stats["parts"]) == 3
    assert _gone(pid)


@blender
def test_the_makers_blender_dies_with_its_parent(tmp_path):
    script = textwrap.dedent(f"""
        import os, signal
        from types import SimpleNamespace
        from mkmmd.native import partmaker as PM
        ctx = SimpleNamespace(project={{"name": "t", "root": {str(tmp_path)!r}, "fps": 30.0, "frame0": 1,
                                       "duration": 1.0, "data": {{}}}}, cache={str(tmp_path / "cache")!r})
        m = PM.Maker(ctx)
        m.make("data", "v", "mkmmd.blender.part_dump:versions", folder={str(tmp_path / "v")!r})
        print(m.proc.pid, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    """)
    p = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONPATH=ROOT))
    assert p.returncode == -9, p.stderr
    assert _gone(int(p.stdout.split()[-1]))
