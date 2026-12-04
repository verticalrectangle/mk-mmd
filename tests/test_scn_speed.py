"""What the native backend pays for a stage's reads and writes (mkmmd.native.scn_sync), in counts, not times: the
evaluator kept in step (scene texts reopened, key updates), the frame change (evaluations, whole write-backs,
values written), so that a change cannot quietly bring back a cost; and the lazy write-back's result the same as
the eager one's. The small scene of mkr-rig's tests; no Blender."""

import json
from pathlib import Path

import numpy as np
import pytest

from mkmmd import scn
from mkmmd.native import rig
from mkmmd.native import scn_sync as SY

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "mkr" / "mkr-rig" / "tests" / "data" / "scene" / "small"

if not rig.library_path().is_file():
    pytest.skip(f"mkr-rig's library is not built ({rig.library_path()})", allow_module_level=True)

from mkmmd.native.scn_native import Scene  # noqa: E402


def counts(sc):
    t, c = sc.sync.times, sc.sync.counts
    return {"opens": t["opens"], "key_updates": t["key_updates"], "patches": t.get("patches", 0),
            "evals": c["evals"], "parts": c["parts"], "whole": c["whole"], "stored": c["stored"]}


def grew(sc, before):
    now = counts(sc)
    return {k: now[k] - before[k] for k in now}


def test_reads_after_a_frame_change_cost_what_they_read():
    """A stage's walk: samples, frame changes, world and stored reads: the evaluator is opened once, each frame
    change evaluated only where first read (the objects read and what they depend on: `settle_part`; never the whole
    scene), nothing written back whole, only the values read written."""
    sc = Scene.read(SMALL)
    dancer, rig_ob, holder = sc.objects["Dancer"], sc.objects["Rig"], sc.objects["Holder"]
    req = scn.Request().world(dancer).world(sc.objects["Switch"])
    c0 = counts(sc)
    for _ in range(20):
        sc.sample(req, np.arange(1, 49, dtype=np.float64))
    g = grew(sc, c0)
    assert g["opens"] <= 1 and g["key_updates"] == 0 and g["evals"] == 0 and g["stored"] == 0
    c1 = counts(sc)
    for f in (5, 9, 13):
        sc.goto(f)
        for _ in range(50):
            sc.world(dancer)
            sc.world(holder)
            tuple(dancer.location)
    g = grew(sc, c1)
    assert g["opens"] == 0 and g["key_updates"] == 0
    assert g["evals"] == 0                     # no whole evaluation for a read
    assert 0 < g["parts"] <= 3 * 5             # a few parts a frame change (the objects read, a parent, the
    #                                            values, the hidden check), however many reads
    assert g["whole"] == 0                     # no whole write-back without a save or an unplaceable change
    slots = sum(1 for s in sc.sync.animated() if s[:2] == ("objects", "Dancer"))
    assert 0 < g["stored"] <= 3 * slots         # Dancer's slots only, once a frame change


def test_key_writes_do_not_reopen():
    """Keys of an existing curve written between samples: handed over as keys (no scene text), whatever the
    number of writes."""
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Keyed", None)
    sc.key(e, "location", 2, [1.0, 20.0], [0.0, 1.0], interp="LINEAR")
    req = scn.Request().world(e)
    sc.sample(req, [1.0])
    c0 = counts(sc)
    for i in range(10):
        k = sc.keys(e, "location", 2)
        sc.key(e, "location", 2, k.frame, k.value + np.float32(0.25), interp="LINEAR")
        sc.sample(req, [float(1 + i)])
    g = grew(sc, c0)
    assert g["opens"] <= 1 and g["key_updates"] <= 10 and g["whole"] == 0


def test_structural_changes_reopen_once_each():
    sc = Scene.read(SMALL)
    req = scn.Request().world(sc.objects["Dancer"])
    sc.sample(req, [1.0])
    c0 = counts(sc)
    for i in range(3):
        e = sc.make("empty", f"Probe{i}", None)
        sc.key(e, "location", 0, [1.0, 9.0], [0.0, float(i + 1)], interp="LINEAR")
        sc.sample(scn.Request().world(e), [5.0])
    g = grew(sc, c0)
    assert g["whole"] == 0
    if SY.PATCH:
        assert g["opens"] == 0 and g["patches"] <= 3                     # structural patches, no scene text
    else:
        assert g["opens"] <= 3


def test_save_writes_back_once(tmp_path):
    sc = Scene.read(SMALL)
    for f in (3, 7, 11, 15):
        sc.goto(f)
        sc.world(sc.objects["Dancer"])
    c0 = counts(sc)
    sc.save(tmp_path / "out")
    g = grew(sc, c0)
    assert g["whole"] == 1 and g["evals"] == 4     # the save: each logged frame change evaluated whole once


def _saved(path):
    with open(path / "scene.json") as f:
        return json.load(f)


@pytest.mark.parametrize("reads", ["none", "world", "stored", "all"])
def test_lazy_write_back_is_the_eager_one(tmp_path, reads):
    """Frame changes, updates and scoped walks with reads of some datablocks in between (paid one by one) save
    the same scene as paying everything at each frame change."""

    def run(eager, out):
        sc = Scene.read(SMALL)
        dancer, holder, rig_ob = sc.objects["Dancer"], sc.objects["Holder"], sc.objects["Rig"]
        req = scn.Request().world(dancer).world(sc.objects["Switch"])
        steps = [lambda: sc.goto(7), lambda: sc.sample(req, [2.0, 30.0]),
                 lambda: sc.sample(req, [4.0, 21.0], then="last"), lambda: sc.goto(33),
                 lambda: setattr(holder, "location", (0.5, 0.25, 0.0)), lambda: sc.update(), lambda: sc.goto(12)]
        for step in steps:
            step()
            if eager:
                sc.sync.stand()
            elif reads in ("world", "all"):
                sc.world(holder)
            if not eager and reads in ("stored", "all"):
                tuple(dancer.location)
                tuple(sc.objects["Wire"].data.splines[0].points[0].co)
        sc.save(out)
        return _saved(out)

    assert run(False, tmp_path / "lazy") == run(True, tmp_path / "eager")


def test_a_pose_like_stage_counts(tmp_path):
    """A pose-like stage (goals made and keyed, sampled, frame changes read, keys written again): structural patches
    and key hand-overs (no scene text reopened), no whole evaluation before the save, one whole write-back there."""
    sc = Scene.read(SMALL)
    dancer = sc.objects["Dancer"]
    sc.sample(scn.Request().world(dancer), [1.0])
    c0 = counts(sc)
    for i in range(4):
        e = sc.make("empty", f"Goal{i}", None)
        sc.key(e, "location", 0, [1.0, 30.0], [0.0, float(i + 1)], interp="LINEAR")
        sc.sample(scn.Request().world(e).world(dancer), np.arange(1, 31, dtype=np.float64))
        sc.goto(10 + i)
        sc.world(e)
        tuple(dancer.location)
        k = sc.keys(e, "location", 0)
        sc.key(e, "location", 0, k.frame, k.value + np.float32(0.5), interp="LINEAR")
    g = grew(sc, c0)
    if SY.PATCH:
        assert g["opens"] == 0 and g["patches"] <= 4
    # (one whole evaluation of the oldest logged change: the walks' held debts of `Switch`, a keyed-hide object
    # outside them, lengthen the log past KEEP)
    assert g["key_updates"] <= 4 and g["evals"] <= 1 and g["whole"] == 0
    c1 = counts(sc)
    sc.save(tmp_path / "out")
    assert grew(sc, c1)["whole"] == 1


def test_logged_frame_changes_are_bounded():
    """Frame changes read one after another: an object read later decides at most `KEEP` of them (the older ones
    are evaluated whole once each), not every frame change since the last save."""
    sc = Scene.read(SMALL)
    dancer, holder = sc.objects["Dancer"], sc.objects["Holder"]
    for f in range(1, 31):
        sc.goto(f)
        sc.world(dancer)
    assert len(sc.sync.log) - sc.sync._done <= SY.KEEP
    c0 = counts(sc)
    sc.world(holder)
    g = grew(sc, c0)
    assert g["evals"] == 0 and g["parts"] <= 2 * SY.KEEP


def test_update_evaluates_what_the_file_keyed_after_its_evaluation(tmp_path):
    """An object keyed in a scene file after Blender last evaluated it (its stored values are not its keys' on the
    file's frame: the one-stage form's truck) counts as changed since its last evaluation: `update()` writes its
    keys' values; an object the file's frame gives stays as stored. One settle at load, none more."""
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Late", None)
    f = sc.m._doc["scene"]["frame_current"]
    sc.key(e, "location", 0, [f - 10.0, f + 30.0], [0.0, 40.0], interp="LINEAR")
    sc.save(tmp_path / "keyed")                # no frame change: the stored location stays 0
    sc = Scene.read(tmp_path / "keyed")
    before = tuple(sc.objects["Dancer"].location)
    assert sc.objects["Late"].location[0] == 0.0
    sc.update()
    assert sc.objects["Late"].location[0] == 10.0
    assert tuple(sc.objects["Dancer"].location) == before
    assert sc.sync.counts["load"] == 1 and sc.sync.counts["evals"] == 0


def test_saved_variables_read_their_targets_as_stored(tmp_path):
    """A driver variable's saved `targets[0].value` is its target's stored value at the save (what the scene file's
    dump resolves), with or without a frame change since it was written."""
    sc = Scene.read(SMALL)
    sc.objects["Holder"]["color"] = 7.0
    sc.save(tmp_path / "out")
    d = _saved(tmp_path / "out")
    lens = next(a for a in d["anim"] if a["owner"]["name"] == "LensData")
    assert lens["drivers"][0]["variables"][0]["targets"][0]["value"] == 7.0


def test_rest_reads_do_not_take_frame_changes():
    """An armature's rest data (no slot of it is animated) is read after frame changes: nothing is taken or paid
    for it (SimSpeed's collider reads); an object read then takes them."""
    sc = Scene.read(SMALL)
    for f in (5, 9, 13):
        sc.goto(f)
        for b in sc.objects["Rig"].data.bones:
            tuple(b.head_local)
    c = sc.sync.counts
    assert c["takes"] == 0 and c["pays"] == 0
    tuple(sc.objects["Dancer"].location)
    assert c["takes"] > 0 and c["pays"] == 1


def test_reads_of_what_no_frame_change_writes_take_nothing():
    """After frame changes, reads of an object's properties no curve or driver writes (Switch's location: its
    action keys its custom properties and visibility) take nothing (StagesMid's structural reads); a read of an
    animated one takes them."""
    sc = Scene.read(SMALL)
    sw = sc.objects["Switch"]
    for f in (5, 9, 13):
        sc.goto(f)
        tuple(sw.location)
        tuple(sw.scale)
    c = sc.sync.counts
    assert c["takes"] == 0 and c["pays"] == 0
    sw["count"]
    assert c["takes"] > 0 and c["pays"] == 1


def test_pose_reads_take_only_what_is_animated():
    """A pose bone's keys no curve writes (Rig's upper bone's scale; PerformKeep's `mmd_bone` names) take nothing;
    its keyed location takes the frame changes."""
    sc = Scene.read(SMALL)
    pb = sc.objects["Rig"].pose.bones["upper"]
    for f in (5, 9):
        sc.goto(f)
        tuple(pb.scale)
    c = sc.sync.counts
    assert c["takes"] == 0 and c["pays"] == 0
    tuple(pb.location)
    assert c["takes"] > 0 and c["pays"] == 1
