"""mkr-rig through its C interface (`mkmmd.native.rig`): the evaluator's little scenes against Blender's truth dumps,
F-curves against Blender's `FCurve.evaluate` cases, the errors, and (when its scene file exists) the bench."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import rig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "mkr" / "mkr-rig" / "tests" / "data"
BENCH = Path.home() / "mk-scratch" / "native" / "scenes" / "bench13"
BENCH_TRUTH = Path.home() / "mk-scratch" / "native" / "truth" / "bench13"
TOL = 2e-5
FAR = 50.0

if not rig.library_path().is_file():
    pytest.skip(f"mkr-rig's library is not built ({rig.library_path()})", allow_module_level=True)


def truth(d: Path) -> dict:
    t = json.loads((d / "truth.json").read_text())

    def arr(spec):
        return np.fromfile(d / spec["file"], dtype="<f4").reshape(spec["shape"]).astype(np.float64)

    out = {
        "frames": arr(t["frames"]),
        "objects": t["objects"]["names"],
        "matrix_world": arr(t["objects"]["matrix_world"]).reshape(-1, len(t["objects"]["names"]), 4, 4),
        "hide_render": arr(t["objects"]["hide_render"]),
        "armatures": {a["name"]: (a["bones"], a) for a in t["armatures"]},
        "shape_keys": {k["name"]: k for k in t["shape_keys"]},
        "influences": t["influences"],
    }
    out["arr"] = arr
    return out


def cases():
    return sorted(p.name for p in (DATA / "eval").iterdir() if (p / "scene" / "scene.json").is_file())


@pytest.mark.parametrize("case", cases())
def test_scene_against_blender(case):
    d = DATA / "eval" / case
    tr = truth(d / "truth")
    sc = rig.open(d / "scene")
    arms = {a: bones for a, (bones, _) in tr["armatures"].items()}
    s = sc.sampler(objects=tr["objects"], armatures=arms)
    assert s.scoped
    got = s.sample(tr["frames"])
    for i, o in enumerate(s.outputs[0]["ik"]):
        if not o:
            np.testing.assert_allclose(got["objects"][:, i], tr["matrix_world"][:, i], rtol=0, atol=TOL,
                                       err_msg=f"{case}: {tr['objects'][i]}")
    # An armature outside the depsgraph keeps a saved pose the scene file does not hold: named, not compared.
    held = {u.split("'")[1] for u in s.unsupported if u.startswith("armature '")}
    for name, (bones, spec) in tr["armatures"].items():
        if name in held:
            continue
        want = tr["arr"](spec).reshape(-1, len(bones), 4, 4)
        ik = next(o["ik"] for o in s.outputs if o.get("name") == name)
        keep = ~np.array(ik, dtype=bool)
        np.testing.assert_allclose(got["bones"][name][:, keep], want[:, keep], rtol=0, atol=TOL, err_msg=f"{case}: {name}")

    # The whole evaluator: shape keys, hide_render, and the matrices bit for bit the scoped evaluator's.
    w = sc.sampler(objects=tr["objects"], armatures=arms, shape_keys=list(tr["shape_keys"]),
                   hide_render=tr["objects"])
    assert not w.scoped
    whole = w.sample(tr["frames"])
    assert np.array_equal(whole["objects"], got["objects"])
    for name in arms:
        assert np.array_equal(whole["bones"][name], got["bones"][name])
    assert np.array_equal(whole["hide_render"], tr["hide_render"] != 0)
    for name, spec in tr["shape_keys"].items():
        np.testing.assert_allclose(whole["shape_keys"][name], tr["arr"](spec), rtol=0, atol=TOL, err_msg=f"{case}: {name}")


def test_slots_keyed_influence():
    """A constraint's keyed influence read as a slot, scoped, against the truth dump's influences."""
    d = DATA / "eval" / "keyed_influence"
    tr = truth(d / "truth")
    sc = rig.open(d / "scene")
    entries = tr["influences"]["entries"]
    assert entries
    slots = []
    for e in entries:
        path = (f'pose.bones["{e["bone"]}"].' if e["bone"] else "") + f'constraints["{e["constraint"]}"].influence'
        slots.append(("objects", e["owner"], path, 0))
    s = sc.sampler(slots=slots)
    assert s.scoped
    got = s.sample(tr["frames"])["slots"]
    np.testing.assert_allclose(got, tr["arr"](tr["influences"]), rtol=0, atol=TOL)


def scene_parts(d: Path):
    text = (d / "scene.json").read_bytes()
    arrays = json.loads(text)["arrays"]
    keys = {k: np.fromfile(d / a["file"], dtype=a["dtype"]).reshape(a["shape"]) for k, a in arrays.items()}
    return text, keys


def test_open_parts_borrows_and_agrees():
    d = DATA / "eval" / "keyed_influence" / "scene"
    text, keys = scene_parts(d)
    a = rig.open_parts(text, keys)
    assert a._keep[0].ctypes.data == keys["key_frame"].ctypes.data  # borrowed, not copied
    del keys  # the scene keeps the arrays alive
    b = rig.open(d)
    tr = truth(d.parent / "truth")
    req = {"objects": tr["objects"], "armatures": list(tr["armatures"]), "hide_render": tr["objects"]}
    fa, fb = a.sample(tr["frames"], **req), b.sample(tr["frames"], **req)
    assert np.array_equal(fa["objects"], fb["objects"])
    assert np.array_equal(fa["hide_render"], fb["hide_render"])
    for k in fb["bones"]:
        assert np.array_equal(fa["bones"][k], fb["bones"][k])


def fcurve_cases():
    out = []
    for p in sorted((DATA / "fcurve").glob("*.json")):
        out.extend(json.loads(p.read_text())["cases"])
    assert len(out) > 50
    return out


def curve_arrays(c):
    k = np.array([row[:6] for row in c["keys"]], dtype=np.float64).reshape(-1, 6)
    interp = np.array([rig.INTERPOLATION[row[6]] for row in c["keys"]], dtype=np.uint8)
    return k[:, 0], k[:, 1], interp, k[:, 2:6]


def test_curves_against_blender():
    cs = fcurve_cases()
    singles = []
    for c in cs:
        fr, va, ip, h = curve_arrays(c)
        got = rig.curve_eval(fr, va, ip, c["frames"], handles=h, extrapolation=c["extrapolation"],
                             discrete=c["discrete"], integer=c["integer"])
        want = np.array(c["values"])
        scale = max(np.ptp(np.concatenate([want, va])), 1.0)
        assert np.abs(got - want).max(initial=0) / scale <= 2e-5, c["name"]
        singles.append(got)
    # The batch form: every case at once, each at its own frames, the same numbers.
    parts = [curve_arrays(c) for c in cs]
    ks = np.concatenate([[0], np.cumsum([len(p[0]) for p in parts])])
    ss = np.concatenate([[0], np.cumsum([len(c["frames"]) for c in cs])])
    got = rig.curves_eval(
        ks, np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]), np.concatenate([c["frames"] for c in cs]), sample_start=ss,
        handles=np.concatenate([p[3] for p in parts]),
        extrapolation=[rig.EXTRAPOLATION[c["extrapolation"]] for c in cs],
        discrete=[c["discrete"] for c in cs], integer=[c["integer"] for c in cs])
    assert np.array_equal(got, np.concatenate(singles))


def test_curves_batch_speed():
    """60,000 Bezier curves of 30 keys, each at 30 frames: milliseconds."""
    rng = np.random.default_rng(1)
    nc, nk = 60_000, 30
    fr = np.tile(np.arange(nk, dtype=np.float64) * 4.0, nc)
    va = rng.normal(size=nc * nk)
    h = np.stack([fr - 1.0, va, fr + 1.0, va], axis=1)
    ks = np.arange(nc + 1, dtype=np.uint64) * nk
    at = np.linspace(-2.0, 4.0 * nk, 30)
    rig.curves_eval(ks[:2], fr[:nk], va[:nk], 2, at, handles=h[:nk])  # warm
    t = time.perf_counter()
    out = rig.curves_eval(ks, fr, va, 2, at, handles=h)
    dt = time.perf_counter() - t
    print(f"curves_eval: {nc} curves x {len(at)} frames in {dt * 1e3:.1f} ms")
    assert out.shape == (nc, len(at))
    i = 12345
    one = rig.curve_eval(fr[i * nk:(i + 1) * nk], va[i * nk:(i + 1) * nk], 2, at, handles=h[i * nk:(i + 1) * nk])
    assert np.array_equal(out[i], one)
    assert dt < 1.0


def test_errors():
    sc = rig.open(DATA / "eval" / "cross_armature" / "scene")
    with pytest.raises(rig.RigError, match="no object 'nope'"):
        sc.sampler(objects=["nope"])
    with pytest.raises(rig.RigError, match="no bone 'nope'"):
        sc.sampler(armatures={"RigA": ["nope"]})
    with pytest.raises(rig.RigError, match="nothing animates or drives"):
        sc.sampler(slots=[("objects", "RigA", "location", 0)])
    with pytest.raises(rig.RigError, match="scene.json"):
        rig.open(DATA / "eval")
    with pytest.raises(rig.RigError, match="without handles"):
        rig.curve_eval([1, 2], [0, 1], [2, 2], [1.5])
    with pytest.raises(rig.RigError, match="easing"):
        rig.curve_eval([1, 2], [0, 1], [12, 1], [1.5])
    with pytest.raises(rig.RigError, match="curve 1.*not sorted"):
        rig.curves_eval([0, 2, 4], [1, 2, 3, 2], [0, 1, 0, 1], 1, [1.5])
    text, keys = scene_parts(DATA / "eval" / "cross_armature" / "scene")
    keys["key_value"] = keys["key_value"][:-1]
    with pytest.raises(rig.RigError, match="key_value"):
        rig.open_parts(text, keys)
    s = sc.sampler(objects=["RigA"])
    with pytest.raises(rig.RigError, match="outputs given"):
        rig._check(rig.lib().mkr_rig_sample(s._h, None, 0, None, None, 0))


@pytest.mark.skipif(not (BENCH / "scene.json").is_file(), reason="no bench scene file")
def test_bench_one_armature_every_frame():
    t = time.perf_counter()
    sc = rig.open(BENCH)
    t_open = time.perf_counter() - t
    j = json.loads((BENCH / "scene.json").read_text())
    arms = [o["name"] for o in j["objects"] if o["type"] == "ARMATURE" and o.get("in_scene", True)]
    arm = max(arms, key=lambda a: len(next(o for o in j["objects"] if o["name"] == a)["pose"]["bones"]))
    frames = np.arange(j["scene"]["frame_start"], j["scene"]["frame_end"] + 1, dtype=np.float64)
    t = time.perf_counter()
    s = sc.sampler(objects=[arm], armatures=[arm])
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    got = s.sample(frames)
    t_sample = time.perf_counter() - t
    bones = got["bones"][arm]
    print(f"bench: open {t_open:.3f} s; sampler (scoped) {t_build:.3f} s; {arm}: {bones.shape[1]} bones x "
          f"{len(frames)} frames {t_sample:.3f} s")
    # The whole evaluator (`mkr-rig check`'s) gives the same numbers, bit for bit.
    whole = sc.sampler(objects=[arm], armatures=[arm], hide_render=[arm]).sample(frames)
    assert np.array_equal(whole["bones"][arm], bones)
    assert np.array_equal(whole["objects"], got["objects"])
    if not (BENCH_TRUTH / "truth.json").is_file():
        return
    tr = truth(BENCH_TRUTH)
    names, spec = tr["armatures"][arm]
    assert np.array_equal(tr["frames"], frames)
    out = next(o for o in s.outputs if o["kind"] == "bones")
    assert out["names"] == names
    want = tr["arr"](spec).reshape(len(frames), len(names), 4, 4)
    world = np.einsum("fij,fbj->fbi", got["objects"][:, 0], bones[:, :, :, 3])[..., :3]
    far = np.abs(world).max(axis=-1) >= FAR
    ik = np.array(out["ik"], dtype=bool)[None, :].repeat(len(frames), 0)
    err = np.abs(bones - want).max(axis=(-1, -2))
    # `mkr-rig check`'s tolerances: 2e-5 near the origin, 2e-4 far; IK-moved 2e-4 near, 5e-4 far.
    print(f"bench: largest difference from Blender: near {err[~far & ~ik].max(initial=0):.2e}, "
          f"far {err[far & ~ik].max(initial=0):.2e}, IK {err[ik].max(initial=0):.2e}")
    assert err[~far & ~ik].max(initial=0) <= 2e-5
    assert err[far & ~ik].max(initial=0) <= 2e-4
