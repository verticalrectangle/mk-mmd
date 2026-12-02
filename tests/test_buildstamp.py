"""A build with nothing changed is not run again (mkmmd.core.buildstamp): what its stamp vouches for, and every way it
stops vouching. A table of mk.toml the build did not read is no input; what it took from the cut's plan is."""
import copy
import json
import os
import pickle

from mkmmd.core import buildstamp as BS

P = {"fps": 30.0, "frame0": 1, "data": {"scene": {"end": 90}}}         # Project.to_job() of a project with one table


def _project(tmp_path):
    (tmp_path / "models").mkdir()
    model = tmp_path / "models" / "a.pmx"
    model.write_bytes(b"model" * 100)
    code = tmp_path / "code.py"
    code.write_text("x = 1\n")
    out = tmp_path / "build" / "t.blend"
    out.parent.mkdir()
    out.write_bytes(b"blend")
    (tmp_path / "build" / "t.bake").mkdir()
    (tmp_path / "build" / "t.bake" / "bake.bin").write_bytes(b"bake")
    cache = tmp_path / ".mk" / "cache"
    (cache / "grip").mkdir(parents=True)
    (cache / "grip" / "g.npz").write_bytes(b"grip")
    reads = {"files": {str(model): BS.file_stamp(model), str(cache / "grip" / "g.npz"): BS.file_stamp(cache / "grip" / "g.npz"),
                       str(out.parent / "t.bake" / "bake.bin"): BS.file_stamp(out.parent / "t.bake" / "bake.bin")},
             "dirs": [str(tmp_path / "models")], "code": [str(code)], "tables": ["scene"], "derived": []}
    stamp = BS.path(cache, out)
    return model, code, out, cache, reads, stamp


def _touch(p, ns=10**9):
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + ns))


def test_an_unchanged_build_answers_the_last_report_and_its_own_files_are_no_inputs(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    assert BS.record(stamp, "k", reads, out, [cache], {"stages": {"bake": {}}}, P) is None
    assert BS.check(stamp, "k", out, P) == {"stages": {"bake": {}}}
    doc = json.loads(stamp.read_text())
    assert sorted(doc["files"]) == sorted([str(model), str(code)])       # the cache and the bake are not inputs
    assert list(doc["dirs"]) == [str(tmp_path / "models")]
    assert sorted(doc["made"]) == sorted([str(out), str(out.parent / "t.bake" / "bake.bin")])
    (cache / "grip" / "g.npz").write_bytes(b"another grip")               # a cache entry: keyed by its own inputs
    assert BS.check(stamp, "k", out, P) is not None


def test_a_touched_file_with_the_same_content_keeps_the_stamp_and_its_new_mtime_is_kept(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, P)
    _touch(model)
    assert BS.check(stamp, "k", out, P) == {"ok": 1}
    assert json.loads(stamp.read_text())["files"][str(model)][1] == os.stat(model).st_mtime_ns


def test_any_change_to_the_job_an_input_the_code_a_folder_or_what_was_made_runs_the_build(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)

    def fresh():
        BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, P)
        assert BS.check(stamp, "k", out, P) == {"ok": 1}

    fresh()
    assert BS.check(stamp, "other job", out, P) is None
    model.write_bytes(b"MODEL" * 100)                                     # same size, other content, newer mtime
    _touch(model)
    assert BS.check(stamp, "k", out, P) is None
    reads["files"][str(model)] = BS.file_stamp(model)
    fresh()
    code.write_text("x = 2\n")
    _touch(code)
    assert BS.check(stamp, "k", out, P) is None
    fresh()
    (tmp_path / "models" / "b.pmx").write_bytes(b"new")                  # a folder the build listed
    assert BS.check(stamp, "k", out, P) is None
    fresh()
    _touch(out)                                                           # the .blend saved again by hand
    assert BS.check(stamp, "k", out, P) is None
    fresh()
    (out.parent / "t.bake" / "bake.bin").unlink()                         # the bake removed
    assert BS.check(stamp, "k", out, P) is None
    fresh()
    model.unlink()
    assert BS.check(stamp, "k", out, P) is None


def test_a_file_that_changed_while_the_build_ran_leaves_no_stamp(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, P)
    model.write_bytes(b"edited while it ran")
    assert BS.record(stamp, "k", reads, out, [cache], {"ok": 2}, P) == str(model)
    assert not stamp.exists()
    assert BS.check(stamp, "k", out, P) is None


def test_the_tables_note_each_table_looked_at_and_a_read_of_the_whole_notes_them_all():
    t = BS.Tables({"cast": [1], "fx": [2], "post": {}})
    t.get("cast")
    assert "shot" not in t                                                # looked for, absent: noted
    assert t.read == {"cast", "shot"}
    for whole in (dict, lambda d: {**d}, lambda d: (lambda **k: k)(**d), json.dumps, copy.copy, copy.deepcopy, list,
                  len, bool, lambda d: d == {}, lambda d: pickle.dumps(d), lambda d: d | {}, lambda d: {} | d):
        t.read.clear()
        whole(t)
        assert BS.ALL in t.read, whole
    assert type(copy.deepcopy(t)) is dict and type(t.copy()) is dict
    t.read.clear()
    with t.taking("cut"):
        t.get("fx")
        list(t)
    assert t.read == set() and t.taken == {"cut"}


def _plan_project(fx, shots=None):
    shots = shots or [{"name": "a", "from": 0.0, "to": 2.0}, {"name": "b", "from": 2.0, "to": 4.0}]
    return {"fps": 30.0, "frame0": 1, "data": {"project": {"duration": 4.0}, "output": [{"name": "t", "size": [64, 36]}],
                                              "shot": shots, "fx": fx, "post": {"crf": 12}}}


def test_a_table_no_stage_read_is_no_input_and_the_cut_counts_by_what_the_build_takes_from_it(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    reads.update(tables=["output", "project", "shot"], derived=["cut"])  # an [[fx]] read only through the cut's plan
    lens = {"kind": "lens", "from": 1.9, "to": 2.1, "center": {"point": "obj('hole').loc"}, "radius_m": 0.5}
    tint = {"kind": "tint", "from": 0.0, "to": 1.0, "color": "#FF0000"}
    base = _plan_project([tint, lens])
    BS.record(stamp, "k", reads, out, [cache], {"stages": {"shots": {"_cut_effects": "old"}}}, base)

    def build_runs(change):
        p = copy.deepcopy(base)
        change(p["data"])
        return BS.check(stamp, "k", out, p) is None

    def colour(d):
        d["fx"][0]["color"] = "#00FF00"
    assert not build_runs(colour)                                         # a tint's colour: nothing the build takes
    assert not build_runs(lambda d: d["post"].update(crf=20))             # [post]: no stage reads it
    assert not build_runs(lambda d: d.update(set=[{"name": "s"}]))        # a table no stage read, added
    assert not build_runs(lambda d: d["fx"][1].update(radius_m=0.7))      # the lens's size: its point is the same
    effects = json.loads(stamp.read_text())["result"]["stages"]["shots"]["_cut_effects"]
    assert [fx["kind"] for fx in effects["fx"]] == ["tint", "lens"]       # the report tells today's cut
    assert not build_runs(lambda d: d["fx"][1].update(radius_m=0.7))      # (the next check needs no plan)
    assert build_runs(lambda d: d["fx"][1]["center"].update(point="obj('peg').loc"))   # the point the bake evaluates
    assert build_runs(lambda d: d["fx"][1].update(to=2.5))                # its frames
    assert build_runs(lambda d: d["shot"][0].update(to=1.5))              # a table a stage read
    reads["tables"] = [BS.ALL]                                            # a build that read mk.toml whole
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)
    assert build_runs(lambda d: d["post"].update(crf=20))


def test_what_cannot_be_derived_here_never_vouches_for_a_build(tmp_path, monkeypatch):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    reads.update(tables=["shot"], derived=["cut"])

    def broken(project):
        raise ValueError("a plan this Python cannot make")
    monkeypatch.setitem(BS.DERIVED, "cut", broken)
    base = _plan_project([])
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)
    assert BS.check(stamp, "k", out, base) == {"ok": 1}                  # the same mk.toml: nothing to derive
    other = copy.deepcopy(base)
    other["data"]["post"]["crf"] = 20                                     # unread, but the cut cannot be told the same
    assert BS.check(stamp, "k", out, other) is None


def _camera_project(tmp_path, **record):
    """A stamp of a build whose shots stage kept what it read (`camera`), its two shots a (a lens) and b."""
    model, code, out, cache, reads, stamp = _project(tmp_path)
    samples = cache / "build" / "s.shots.json"
    samples.parent.mkdir(parents=True, exist_ok=True)
    samples.write_text("{}")
    shots = [{"name": "a", "from": 0.0, "to": 2.0, "at": [0, -4, 1], "look": "cast:rin.head", "lens": 35},
             {"name": "b", "from": 2.0, "to": 4.0, "at": [1, -3, 1], "look": [0, 0, 1], "mount": "car",
              "aspect": {"t": {"lens": 50}}}]
    base = dict(_plan_project([], shots), outputs=[{"name": "t", "size": [64, 36]}])   # (Project.to_job())
    reads.update(tables=["output", "project", "shot", "cast"], derived=["cut"],
                 by={"shot": ["shots"], "cast": ["cast", "pose"], "output": ["scene"], "project": [""]},
                 camera={"samples": str(samples), "points": ['"cast:rin.head"'], "mounts": ["car"], "refused": [],
                         "touched": [], **record})
    BS.record(stamp, "k", reads, out, [cache], {"stages": {"shots": {}}}, base)
    return out, stamp, base, reads, cache


def test_a_change_to_some_shots_cameras_alone_is_told_apart_from_everything_else(tmp_path):
    out, stamp, base, reads, cache = _camera_project(tmp_path)

    def redo(change):
        p = copy.deepcopy(base)
        change(p["data"])
        got = BS.cameras(stamp, "k", out, p)
        return got and got["shots"]
    assert redo(lambda d: d["shot"][0].update(lens=40)) == ["a"]
    assert redo(lambda d: d["shot"][1]["aspect"]["t"].update(lens=60, roll=3)) == ["b"]
    assert redo(lambda d: (d["shot"][0].update(to=2.5), d["shot"][1].update(**{"from": 2.5}))) == ["a", "b"]
    assert redo(lambda d: d["shot"][1].update(keys=[{"t": 2.0}, {"t": 4.0, "at": [2, -3, 1]}])) == ["b"]
    assert not redo(lambda d: d["shot"][0].update(style="vector"))            # a look: not the camera alone
    assert not redo(lambda d: d["shot"][0].update(name="c"))
    assert not redo(lambda d: d["shot"][1]["aspect"]["t"].update(style="vector"))
    assert not redo(lambda d: d["shot"].append({"name": "c", "from": 4.0, "to": 5.0}))
    assert not redo(lambda d: (d["shot"][0].update(lens=40), d.update(cast=[1])))   # another table too
    assert not redo(lambda d: d["shot"][0].update(look="cast:rin.hand.L"))   # a target the stage never read
    assert not redo(lambda d: d["shot"][1].update(mount="bus"))
    assert redo(lambda d: d["shot"][0].update(**{"from": 1.0})) == ["a"]  # where it cuts in: its camera alone
    assert redo(lambda d: d["shot"][0].update(look=[0, 0, 1])) == ["a"]   # a world point reads nothing
    lens = [dict(base["data"]["shot"][0], lens=40), base["data"]["shot"][1]]
    for name, record in (("refused", {"refused": ["a target names the camera (a light's look)"]}),
                         ("touched", {"touched": ["a@t"]})):
        (tmp_path / name).mkdir()
        out, stamp, base, reads, cache = _camera_project(tmp_path / name, **record)
        assert BS.cameras(stamp, "k", out, dict(base, data=dict(base["data"], shot=lens))) is None
    (tmp_path / "text").mkdir()
    out, stamp, base, reads, cache = _camera_project(tmp_path / "text")
    reads["by"]["shot"] = ["shots", "text"]                                # the lyric zones read the cut
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)
    assert BS.cameras(stamp, "k", out, dict(base, data=dict(base["data"], shot=lens))) is None


def test_a_change_to_a_look_alone_is_told_apart_from_everything_else(tmp_path):
    out, stamp, base, reads, cache = _camera_project(tmp_path)
    reads.update(tables=reads["tables"] + ["vector", "medium", "look"], look={"owned": {"rin": ["skin"]}},
                 by=dict(reads["by"], vector=["shots"], medium=["shots"], look=["", "lights"]))
    BS.record(stamp, "k", reads, out, [cache], {"stages": {"shots": {}}}, base)

    def redo(change):
        p = copy.deepcopy(base)
        change(p["data"])
        got = BS.looks(stamp, "k", out, p)
        return got and (got["tables"], got["owned"])
    rule = {"match": ["skin"], "tone": "fill", "nearer": 0.25}
    assert redo(lambda d: d.update(vector={"materials": [rule]})) == (["vector"], {"rin": ["skin"]})
    assert redo(lambda d: d["shot"][0].update(style="vector", cutout={"lift": 2.5})) == (["shot"], {"rin": ["skin"]})
    assert redo(lambda d: d["shot"][1]["aspect"]["t"].update(style="silhouette"))
    assert redo(lambda d: d.update(medium=[{"from": 1.0, "to": 2.0, "style": "vector"}]))
    assert not redo(lambda d: None)                                          # nothing changed: the stamp holds
    assert not redo(lambda d: d["shot"][0].update(style="vector", lens=40))  # a camera too
    assert not redo(lambda d: d.update(vector={"materials": [rule]}, cast=[1]))   # another table too
    assert not redo(lambda d: d.update(look={"palette": "rose-pine-dawn"}))   # the palette: the lights read it
    assert not redo(lambda d: d["shot"].append({"name": "c", "from": 4.0, "to": 5.0, "style": "vector"}))
    reads["by"]["vector"] = ["shots", "yarn"]                                # another stage read [vector]
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)
    assert not redo(lambda d: d.update(vector={"materials": [rule]}))
    reads["by"]["vector"] = ["shots"]
    del reads["look"]                                                       # a build that kept nothing of the cast
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)
    assert not redo(lambda d: d.update(vector={"materials": [rule]}))

def test_an_expression_that_may_read_a_camera_is_told():
    cams = ["a@16x9", "a@16x9.001"]
    free = ["(lambda o: o.matrix_world @ Vector(o.data.splines[0].points[0].co[:3]))(bpy.data.objects['red_thread']"
            ".evaluated_get(bpy.context.evaluated_depsgraph_get()))", "Vector((-0.2, 0.15, 3.07))",
            "bone('head').head", "obj('hole').loc", "arm('rin').matrix_world.translation"]
    reads = ["screen(bone('head').head)", "cam().loc", "bpy.context.scene.camera.location", "scene.frame_current",
             "bpy.data.objects['a@16x9'].location", "obj('a@16x9').loc", "[o.location for o in bpy.data.objects]",
             "bpy.data.objects['hole'].parent.location", "getattr(bpy.data, 'cameras')", "obj(name).loc",
             "bpy.data.objects['hole'].constraints[0].target.location", "not valid python ("]
    assert [e for e in free if not BS.camera_free(e, cams)] == []
    assert [e for e in reads if BS.camera_free(e, cams)] == []


def test_a_change_to_one_cast_members_tables_alone_is_told_apart_from_everything_else(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    reads["tables"] = ["scene", "cast", "pose", "perform", "stepped", "sim"]
    base = copy.deepcopy(P)
    base["data"].update(cast=[{"name": "rin"}, {"name": "mio"}],
                        pose={"rin": {"hands": {"L": {"grip": "guitar:neck"}}}, "mio": {"sit": "chair"}},
                        perform={"rin": {"blink": True}},
                        stepped=[{"cast": "rin", "from": 0.0, "to": 2.0, "on": [0.5]},
                                 {"cast": "mio", "from": 0.0, "to": 2.0}],
                        sim={"mio": {"families": ["hair"]}})
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1}, base)

    def who(change):
        p = copy.deepcopy(base)
        change(p["data"])
        got = BS.member(stamp, "k", out, p)
        return got and got["member"]
    pole = {"cast": "rin", "point": [0.45, -0.15, 0.85]}
    assert who(lambda d: d["pose"]["rin"]["hands"]["L"].update(pole=pole)) == "rin"
    assert who(lambda d: d["stepped"][0]["on"].append(1.5)) == "rin"
    assert who(lambda d: d["sim"]["mio"].update(families=["hair", "skirt"])) == "mio"
    assert who(lambda d: d["perform"].update(mio={"blink": False})) == "mio"            # a member's table added
    assert who(lambda d: (d["pose"]["rin"].update(sit="chair"), d["perform"]["rin"].update(blink=False))) == "rin"
    assert not who(lambda d: None)                                                     # nothing changed
    assert not who(lambda d: (d["pose"]["rin"].update(sit="chair"), d["pose"]["mio"].update(sit="floor")))   # two
    assert not who(lambda d: d["stepped"][1].update(cast="rin"))                       # a window moved to another
    assert not who(lambda d: d["stepped"].append({"cast": "rin", "from": 3.0, "to": 4.0}))   # an entry added
    assert not who(lambda d: d["pose"].update(ghost={"sit": "chair"}))                 # not a member of the cast
    assert not who(lambda d: (d["pose"]["rin"].update(sit="chair"), d["scene"].update(end=91)))   # another table too
    assert not who(lambda d: d["sim"].update(floor=False))                             # a key of no member
