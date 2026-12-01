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
