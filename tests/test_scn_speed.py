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
    assert 0 < g["parts"] <= 3 * 4             # a few parts a frame change (the objects read, a parent, the
    #                                            values), however many reads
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
