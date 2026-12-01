"""A build with nothing changed is not run again (mkmmd.core.buildstamp): what its stamp vouches for, and every way it
stops vouching."""
import os

from mkmmd.core import buildstamp as BS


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
             "dirs": [str(tmp_path / "models")], "code": [str(code)]}
    stamp = BS.path(cache, out)
    return model, code, out, cache, reads, stamp


def _touch(p, ns=10**9):
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + ns))


def test_an_unchanged_build_answers_the_last_report_and_its_own_files_are_no_inputs(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    assert BS.record(stamp, "k", reads, out, [cache], {"stages": {"bake": {}}}) is None
    assert BS.check(stamp, "k", out) == {"stages": {"bake": {}}}
    import json
    doc = json.loads(stamp.read_text())
    assert sorted(doc["files"]) == sorted([str(model), str(code)])       # the cache and the bake are not inputs
    assert list(doc["dirs"]) == [str(tmp_path / "models")]
    assert sorted(doc["made"]) == sorted([str(out), str(out.parent / "t.bake" / "bake.bin")])
    (cache / "grip" / "g.npz").write_bytes(b"another grip")               # a cache entry: keyed by its own inputs
    assert BS.check(stamp, "k", out) is not None


def test_a_touched_file_with_the_same_content_keeps_the_stamp_and_its_new_mtime_is_kept(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1})
    _touch(model)
    assert BS.check(stamp, "k", out) == {"ok": 1}
    import json
    assert json.loads(stamp.read_text())["files"][str(model)][1] == os.stat(model).st_mtime_ns


def test_any_change_to_the_job_an_input_the_code_a_folder_or_what_was_made_runs_the_build(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)

    def fresh():
        BS.record(stamp, "k", reads, out, [cache], {"ok": 1})
        assert BS.check(stamp, "k", out) == {"ok": 1}

    fresh()
    assert BS.check(stamp, "other job", out) is None
    model.write_bytes(b"MODEL" * 100)                                     # same size, other content, newer mtime
    _touch(model)
    assert BS.check(stamp, "k", out) is None
    reads["files"][str(model)] = BS.file_stamp(model)
    fresh()
    code.write_text("x = 2\n")
    _touch(code)
    assert BS.check(stamp, "k", out) is None
    fresh()
    (tmp_path / "models" / "b.pmx").write_bytes(b"new")                  # a folder the build listed
    assert BS.check(stamp, "k", out) is None
    fresh()
    _touch(out)                                                           # the .blend saved again by hand
    assert BS.check(stamp, "k", out) is None
    fresh()
    (out.parent / "t.bake" / "bake.bin").unlink()                         # the bake removed
    assert BS.check(stamp, "k", out) is None
    fresh()
    model.unlink()
    assert BS.check(stamp, "k", out) is None


def test_a_file_that_changed_while_the_build_ran_leaves_no_stamp(tmp_path):
    model, code, out, cache, reads, stamp = _project(tmp_path)
    BS.record(stamp, "k", reads, out, [cache], {"ok": 1})
    model.write_bytes(b"edited while it ran")
    assert BS.record(stamp, "k", reads, out, [cache], {"ok": 2}) == str(model)
    assert not stamp.exists()
    assert BS.check(stamp, "k", out) is None
