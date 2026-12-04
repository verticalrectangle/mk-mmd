"""mkmmd.native.worldtype against Blender's bake of world-placed texts with seeded words (tests/data/worldtype/record.py:
a kinetic lyric word on a moving post, a value text, a typewriter)."""
import json
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import worldtype as WT

D = np.load(Path(__file__).parent / "data/worldtype/worldtype.npz")


def test_kinetic_word_in_the_world():
    cap = {k[4:]: D[k] for k in D.files if k.startswith("kin_")}
    cap["slots"] = np.array([[0, 0, len(cap["tris"])]])
    n = len(cap["frames"])
    ch = {k: np.full(n, v, np.float32) for k, v in json.loads(str(cap["defaults"])).items()}
    ch.update({k: cap["values"][:, i] for i, k in enumerate(str(x) for x in cap["nodes"])})
    blob = {}

    def put(a, dt):
        blob[len(blob)] = a
        return len(blob) - 1
    st = WT.kinetic_record(cap, json.loads(str(cap["constants"])), ch, np.ones(n, bool), put, lambda m: m)
    np.testing.assert_array_equal(st.frames >= 0, cap["frames"] >= 0)          # Show and mk_show: Blender's frames
    for j, k in enumerate(cap["at"]):
        g = st.geoms[st.frames[k]]["attributes"]
        assert np.abs(blob[g["position"]["offset"]] - cap["gold_pos"][j]).max() < 1e-6
        assert np.abs(blob[g["normal"]["offset"]] - cap["gold_nor"][j]).max() < 1e-6
        np.testing.assert_array_equal(blob[g["attr:mk_alpha"]["offset"]], cap["gold_alpha"][j])


@pytest.mark.parametrize("name", ["w_value", "w_reveal"])
def test_state_per_frame(name):
    truth = D[f"{name}_truth"]
    entry = {"node": [None, str(D[f"{name}_node"]), "outputs", 0],
             "states": {str(s): None for s in D[f"{name}_states"]}}
    picks = WT.state_of({"spec": {"value": {"format": str(D[f"{name}_format"])}}}, entry, D[f"{name}_values"])
    shown = truth != ""
    assert shown.sum() > 10 and len(set(truth[shown])) > 5
    same = dict(zip((str(s) for s in D[f"{name}_states"]), (str(s) for s in D[f"{name}_same"])))
    assert [same[p] for p, s in zip(picks, shown) if s] == list(truth[shown])
