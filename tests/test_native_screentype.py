"""mkmmd.native.screentype: a kinetic word's screen record computed from its keys, against Blender.

The cases (tests/data/screentype/*.npz, recorded by tests/data/screentype/record.py in Blender): seeded words built by
mk's own text tree with every channel (Pop, SquashX/Y, Rot, Dx, Dy, DxPanel, DyPanel, Opacity, Tint, Show, a backing
strip and a world matrix; Yaw, Pitch, Tracking, Weight, Orbit; the wobble with Tracking, Rot and an outline), each frame
as Blender evaluated and drew it and as the bake's reference fit (mkmmd.core.fitgeo) holds it."""
import json
from pathlib import Path

import numpy as np
import pytest

from mkmmd.core import fitgeo as FG
from mkmmd.native import screentype as ST

DATA = Path(__file__).parent / "data" / "screentype"
CASES = ("motion", "tilt", "wobble")


def _load(name):
    z = np.load(DATA / f"{name}.npz")
    meta = json.loads(str(z["meta"]))
    cap = {k[4:]: z[k] for k in z.files if k.startswith("cap:")}
    ch = {k[3:]: z[k] for k in z.files if k.startswith("ch:")}
    drawn = {int(k[6:]): z[k] for k in z.files if k.startswith("drawn:")}
    return meta, cap, ch, drawn, json.loads(str(z["fit"])), z["fit_lit"]


def _encode(meta, cap, ch):
    blob = bytearray()

    def put(a, dt):
        a = np.ascontiguousarray(a, FG.DT[dt])
        blob.extend(b"\0" * (-len(blob) % 16))
        at = len(blob)
        blob.extend(a.tobytes())
        return at

    rec, stats = ST.word_record(cap, meta["constants"], ch, meta["frames"], meta["window"], put)
    return rec, np.frombuffer(bytes(blob), np.uint8)


@pytest.mark.parametrize("name", CASES)
def test_maps_place_every_vertex_where_blender_draws_it(name):
    meta, cap, ch, drawn, fit, fit_lit = _load(name)
    rec, lit = _encode(meta, cap, ch)
    seg, _ = ST.segment(cap)
    src = seg.layout.src
    shown = [k for k, f in enumerate(rec["frames"]) if f >= 0]
    assert shown == meta["shown"]                          # the Show switch and the window: Blender's frames
    for k in sorted(drawn):
        mine = FG.decode(lit, rec, k)
        truth = drawn[k][src]
        err = np.sqrt(((mine["position"].astype(float) - truth) ** 2).sum(1)).max()
        assert err < 2e-6, (k, err)
        ref = FG.decode(fit_lit, fit, k)                   # the bake's fit decodes to the same frame
        assert len(ref["position"]) == len(truth)


@pytest.mark.parametrize("name", CASES)
def test_island_values_are_the_keyed_opacity_and_tint(name):
    """Equal, but for the vertices Blender's outline weld leaves a last bit apart (it mixes the welded points' values:
    one value per island cannot hold that)."""
    meta, cap, ch, drawn, fit, fit_lit = _load(name)
    rec, lit = _encode(meta, cap, ch)
    for k in drawn:
        mine, ref = FG.decode(lit, rec, k), FG.decode(fit_lit, fit, k)
        for key in ref["attrs"]:
            a, b = np.sort(mine["attrs"][key], 0), np.sort(ref["attrs"][key], 0)
            assert np.all(np.abs(a - b) <= np.spacing(np.abs(b))), (k, key)
            assert np.mean(a == b) > 0.95 if name == "motion" else np.array_equal(a, b), (k, key)


def test_refusals_are_named():
    P = {"em": 0.1, "pivot": (0.0, 0.0), "persp": 1.0}
    lay = {"letter": np.zeros(1, int), "copy": -np.ones(1, int)}
    with pytest.raises(ST.ScreenTypeError, match="Drip"):
        ST.frame_maps(P, lay, {"Drip": np.zeros(2)}, 2)
    with pytest.raises(ST.ScreenTypeError, match="tracks"):
        ST.frame_maps(dict(P, orbit={"center": (0, 0), "track": "x"}), lay, {}, 2)
    with pytest.raises(ST.ScreenTypeError, match="wobbling"):
        ST.frame_maps(dict(P, outline={"dz": 0.0}, wobble={"wave": 3.0}), lay, {}, 2)


@pytest.mark.parametrize("name", ("ol_weight", "reveal"))
def test_words_whose_mesh_changes_are_blenders_mesh_on_every_frame(name):
    """A keyed Weight with an outline (the outline is not rigid: a geometry per Weight value from the capture at the
    range's ends, quads split as Blender splits them: they flip from frame 4 to 12) and Reveal (a geometry per typed
    count, here with Weight and an outline too): vertex counts, triangles and positions equal to Blender's."""
    z = np.load(DATA / f"{name}.npz")
    meta = json.loads(str(z["meta"]))
    cap = {k[4:]: z[k] for k in z.files if k.startswith("cap:")}
    ch = {k[3:]: z[k] for k in z.files if k.startswith("ch:")}
    blob = bytearray()

    def put(a, dt):
        a = np.ascontiguousarray(a, FG.DT[dt])
        blob.extend(b"\0" * (-len(blob) % 16))
        at = len(blob)
        blob.extend(a.tobytes())
        return at

    rec, _ = ST.word_record(cap, meta["constants"], ch, meta["frames"], meta["window"], put)
    lit = np.frombuffer(bytes(blob), np.uint8)
    assert [k for k, f in enumerate(rec["frames"]) if f >= 0] == meta["shown"]
    srcs = [cap["src"]] + [cap[k] for k in cap if k.endswith(":src")]          # the typed counts' meshes
    for k in sorted(int(x[5:]) for x in z.files if x.startswith("tris:")):
        src = next(s for s in srcs if len(s) == len(z[f"drawn:{k}"]))
        L = FG.Layout(z[f"tris:{k}"], z[f"slots:{k}"].tolist(), src)
        mine = FG.decode(lit, rec, k)
        assert len(mine["position"]) == len(L.src) and np.array_equal(mine["tris"], L.tris), k
        assert np.abs(mine["position"].astype(float) - z[f"drawn:{k}"][L.src]).max() < 2e-6, k
    no_range = {k: v for k, v in cap.items() if k not in ("P_weight", "weight_at")}
    with pytest.raises(ST.ScreenTypeError, match="keyed Weight with an outline"):
        ST.word_record(no_range, meta["constants"], ch, meta["frames"], meta["window"], put)


class _Sampler:
    def __init__(self, world, values):
        self.world, self.values = world, values

    def sampler(self, objects=(), slots=()):
        self.req = (list(objects), [s[2] for s in slots])
        return self

    def sample(self, frames):
        n = len(frames)
        return {"objects": np.broadcast_to(self.world, (n, len(self.req[0]), 4, 4)),
                "slots": np.stack([self.values[p.split('"')[1]] for p in self.req[1]], 1).reshape(n, -1)}


class _Scene:
    def __init__(self, objects, keyed):
        self.objects, self.keyed = objects, keyed

    def anim_paths(self, owner):
        return self.keyed


def test_words_takes_the_assemblers_inputs(tmp_path):
    """`words` from a fake of what the assembler holds (the evaluator, the scene file, a part with its capture): the
    record is word_record's, the channels the evaluator's (keyed) or the defaults; a word without capture is left out."""
    meta, cap, ch, drawn, fit, fit_lit = _load("motion")
    cdir = tmp_path / "text_w" / "captures" / "000"
    cdir.mkdir(parents=True)
    np.savez(cdir / "kinetic.npz", **cap)
    keyed = [n for n in ch if np.ptp(ch[n]) > 0]
    args = {"object": "w", "tree": "mk_text_w", "constants": meta["constants"],
            "defaults": {n: float(ch[n][0]) for n in ch}}
    (tmp_path / "text_w" / "part.json").write_text(json.dumps(
        {"captures": [{"function": ST.CAPTURE, "args": args, "folder": "captures/000"}]}))
    S = _Scene({"w": {"custom": {"mk_screen": 1, "mk_show": [1, 1 + meta["frames"]], "mk_aspect": "16x9"}},
                "x": {"custom": {"mk_screen": 1}}, "y": {"custom": {}}},
               {f'nodes["{n}"].outputs[0].default_value' for n in keyed})
    sc = _Sampler(np.asarray(meta["constants"]["world"]), ch)
    records, left = ST.words(sc, S, [(tmp_path / "text_w", None)], 1, meta["frames"], lambda a, dt: 0)
    assert [r["name"] for r in records] == ["w"] and [x["name"] for x in left] == ["x"]
    assert sorted(sc.req[1]) == sorted(f'nodes["{n}"].outputs[0].default_value' for n in keyed)
    ref, _ = ST.word_record(cap, meta["constants"], ch, meta["frames"], meta["window"], lambda a, dt: 0)
    assert records[0]["by_frame"]["frames"] == ref["frames"]
